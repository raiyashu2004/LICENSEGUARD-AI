"""Analyst feedback: dispositions and suppression rules.

``record_disposition`` is what the dashboard and the API call when an analyst closes
an alert. ``simulate_analyst_review`` stands in for a real analyst team in the
synthetic demo: it reviews the top alerts and a random sample of quiet accounts and
labels them from the ground truth, so that the supervised phase can be demonstrated.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from . import db

LOOKALIKE_ENV = {"vdi_pool": "vdi", "ci_runner": "ci", "vpn_user": "vpn", "traveller": "travel"}


def record_disposition(alert_id: str | None, account_id: str, label: str, reason: str = "",
                       env_type: str | None = None, analyst: str = "analyst", engine=None) -> dict:
    if label not in ("confirmed", "benign_explained", "false_positive"):
        raise ValueError("label must be confirmed, benign_explained or false_positive")
    engine = engine or db.get_engine()
    row = {"alert_id": alert_id, "account_id": account_id, "label": label, "reason": reason,
           "env_type": env_type, "analyst": analyst, "created_at": datetime.now(timezone.utc).replace(tzinfo=None).replace(microsecond=0)}
    db.insert_row(db.dispositions, row, engine)
    if label == "benign_explained" and env_type:
        db.insert_row(db.environments, {"account_id": account_id, "env_type": env_type,
                                        "note": f"Added from disposition: {reason}",
                                        "created_at": row["created_at"]}, engine)
    if alert_id:
        db.update_row(db.alerts, "alert_id", alert_id, {"status": "resolved"}, engine)
    return row


def simulate_analyst_review(top: int = 60, random_quiet: int = 50, seed: int = 5, engine=None) -> dict:
    engine = engine or db.get_engine()
    run_id = db.latest_run_id(engine)
    if run_id is None:
        raise RuntimeError("Run the pipeline first.")
    truth = db.read_df("SELECT account_id, persona, is_abuse FROM accounts", engine).set_index("account_id")
    reviewed = set(db.read_df("SELECT DISTINCT account_id FROM dispositions", engine)["account_id"])
    alerts = db.read_df("SELECT alert_id, account_id FROM alerts WHERE run_id = :r ORDER BY priority DESC",
                        engine, {"r": run_id})
    alerts = alerts[~alerts["account_id"].isin(reviewed)].head(top)
    counts = {"confirmed": 0, "benign_explained": 0, "false_positive": 0}
    for r in alerts.itertuples(index=False):
        t = truth.loc[r.account_id]
        if bool(t["is_abuse"]):
            label, env = "confirmed", None
        elif t["persona"] in LOOKALIKE_ENV:
            label, env = "benign_explained", LOOKALIKE_ENV[t["persona"]]
        else:
            label, env = "false_positive", None
        record_disposition(r.alert_id, r.account_id, label, "simulated analyst review", env, "sim-analyst", engine)
        counts[label] += 1
    scores = db.read_df("SELECT account_id, p_abuse FROM scores WHERE run_id = :r", engine, {"r": run_id})
    quiet = scores[(scores["p_abuse"] < 0.3) & ~scores["account_id"].isin(reviewed | set(alerts["account_id"]))]
    rng = np.random.default_rng(seed)
    sample = quiet.iloc[rng.permutation(len(quiet))[:random_quiet]] if len(quiet) else quiet
    for r in sample.itertuples(index=False):
        t = truth.loc[r.account_id]
        label = "confirmed" if bool(t["is_abuse"]) else "false_positive"
        record_disposition(None, r.account_id, label, "stratified sample of quiet accounts", None,
                           "sim-analyst", engine)
        counts[label] += 1
    return {"run_id": run_id, "reviewed_alerts": int(len(alerts)), "sampled_quiet": int(len(sample)), **counts}
