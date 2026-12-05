"""End-to-end detection run: events -> features -> L1-L5 -> fusion -> leakage -> explanations -> actions."""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sqlalchemy import delete, func, select, text

from . import db
from .actions.recommender import recommend
from .config import settings
from .detection.baselines import baseline_scores
from .detection.graph import build_graph, graph_features, graph_score
from .detection.rules import evaluate_rules
from .detection.supervised import COMPONENT_COLS, labels_from_dispositions, train_supervised
from .detection.unsupervised import run_unsupervised
from .evaluation import evaluate
from .explain.narratives import build_explanations
from .features.build import build_features
from .scoring.fusion import benign_context, confidence, fuse, misuse_class, severity, sharing_type
from .scoring.leakage import leakage

log = logging.getLogger("licenseguard.pipeline")

EVENT_COLS = ["ts", "event_type", "product_id", "license_id", "license_model", "account_id", "user_ref",
              "user_domain", "fp_hash", "fp_components_hash", "is_vm", "vm_uuid_hash", "is_terminal_server", "ip24", "asn",
              "is_container", "headless", "asn_type", "city", "country", "lat", "lon", "is_vpn", "is_hosting",
              "session_id", "feature_code", "qty", "heartbeat_count", "payment_fp", "sig_ok", "sdk_checksum_ok"]
BOOL_COLS = ["is_vm", "is_terminal_server", "is_container", "headless", "is_vpn", "is_hosting", "sig_ok",
             "sdk_checksum_ok", "debugger_detected"]


def load_inputs(engine=None) -> dict[str, pd.DataFrame]:
    engine = engine or db.get_engine()
    cols = ", ".join(EVENT_COLS)
    chunks = []
    with engine.connect() as conn:
        # read in chunks so the database driver never materialises every row at once
        for chunk in pd.read_sql(text(f"SELECT {cols} FROM events"), conn, chunksize=100_000):
            chunk["ts"] = pd.to_datetime(chunk["ts"])
            for c in BOOL_COLS:
                if c in chunk:
                    chunk[c] = chunk[c].fillna(False).astype(bool)
            chunks.append(chunk)
    events = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=EVENT_COLS)
    accounts = db.read_df("SELECT * FROM accounts", engine)
    accounts["renewal_date"] = pd.to_datetime(accounts["renewal_date"])
    licenses = db.read_df("SELECT * FROM licenses", engine)
    envs = db.read_df("SELECT account_id, env_type FROM environments", engine)
    disp = db.read_df("SELECT * FROM dispositions", engine)
    if not disp.empty:
        disp["created_at"] = pd.to_datetime(disp["created_at"])
    return {"events": events, "accounts": accounts, "licenses": licenses, "environments": envs,
            "dispositions": disp}


def _json(obj) -> str:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (pd.Timestamp, datetime)):
            return o.isoformat()
        if isinstance(o, set):
            return sorted(o)
        return str(o)
    return json.dumps(obj, default=default)


def score_accounts(inputs: dict[str, pd.DataFrame], seed: int = 7) -> tuple[pd.DataFrame, dict]:
    """Run detection and return (scored accounts, side outputs for explanations)."""
    events, accounts, licenses = inputs["events"], inputs["accounts"], inputs["licenses"]
    envs = inputs["environments"].copy()
    disp = inputs["dispositions"]
    if not disp.empty and "env_type" in disp:
        extra = disp[(disp["label"] == "benign_explained") & disp["env_type"].notna()][["account_id", "env_type"]]
        envs = pd.concat([envs, extra], ignore_index=True)
    as_of = events["ts"].max().to_pydatetime()

    t0 = time.time()
    fs = build_features(events, licenses, accounts, envs)
    df = fs.accounts
    log.info("features built for %d accounts in %.1fs", len(df), time.time() - t0)

    g = build_graph(fs.sessions, events, licenses)
    gf = graph_features(g)
    df = df.merge(gf, on="account_id", how="left")
    for c in ("fp_shared_accounts", "linked_trials", "community_size"):
        df[c] = df[c].fillna(0)
    df["linked_accounts"] = df["linked_accounts"].apply(lambda x: x if isinstance(x, list) else [])

    rules = {r.account_id: evaluate_rules(pd.Series(r._asdict())) for r in df.itertuples(index=False)}
    s_base, deviations = baseline_scores(df)
    unsup = run_unsupervised(df, seed=seed)

    comps = []
    for i, row in df.iterrows():
        aid = row["account_id"]
        b = benign_context(row)
        c = fuse(rules[aid], graph_score(row), float(unsup.score.at[i]), float(s_base.at[i]), b)
        comps.append(c)
    comp_df = pd.DataFrame(comps, index=df.index)
    df = pd.concat([df, comp_df], axis=1)
    df["p_abuse"] = df["p_fused"]
    phase = "unsupervised"

    labels = labels_from_dispositions(disp)
    sup = train_supervised(df, labels, settings.min_labels_for_supervised) if len(labels) else None
    if sup is not None:
        df["p_supervised"] = sup.proba
        # The supervised model re-ranks accounts that already show evidence. Without any rule
        # firing or a fused score of at least 0.15 its influence is cut to a quarter, and its
        # output gets the same benign-context discount as other behavioural evidence.
        has_evidence = (df["p_fused"] >= 0.15) | (df["s_rule_hard"] > 0) | (df["s_rule_soft"] > 0)
        gate = np.where(has_evidence, 1.0, 0.25)
        sup_adj = np.where(df["s_rule_hard"] > 0, df["p_supervised"],
                           df["p_supervised"] * (1 - settings.benign_beta * df["benign_context"]))
        df["p_abuse"] = (df["p_fused"] + 0.6 * gate * (sup_adj - df["p_fused"])).clip(0, 1).round(4)
        phase = "supervised"
    else:
        df["p_supervised"] = np.nan

    df = _finalize_account_outcomes(df, rules, as_of)

    side = {"rules": rules, "deviations": deviations, "unsup": unsup, "sup": sup, "credentials": fs.credentials,
            "as_of": as_of, "phase": phase, "labels": int(len(labels))}
    return df, side


def _evidence(row, creds: list[dict]) -> dict:
    keep = ["user_ref", "n_sessions", "n_human_devices", "machine_sessions", "est_low", "est_mid", "est_high",
            "max_concurrency", "handoffs", "impossible_travel", "span_p90_h", "cities_7d_max", "divergence_max",
            "cities", "active_days"]
    return {
        "metrics": {k: row[k] for k in [
            "seats", "creds", "est_humans_low", "est_humans_mid", "est_humans_high", "devices_per_cred_max",
            "handoffs_per_30d", "impossible_travel", "span_p90_max", "cities_7d_max", "divergence_max",
            "peak_concurrency", "active_nodes", "clone_family_max", "activations_per_day_max", "unentitled_calls",
            "unentitled_share", "checksum_fail_rate", "no_heartbeat_rate", "foreign_domains", "foreign_countries",
            "fp_shared_accounts", "linked_trials", "sessions", "active_days", "share_terminal_server",
            "share_machine", "share_vpn"]},
        "credentials": [{k: c.get(k) for k in keep} for c in creds[:6]],
        "linked_accounts": row["linked_accounts"],
        "components": {k: row[k] for k in COMPONENT_COLS + ["p_fused", "p_supervised"]},
        "cohort": row["cohort"],
    }


def _score_and_alert_records(row: pd.Series, feature_cols: list[str], run_id: str, alert_id: str,
                             created: datetime, name: str, rules: dict, deviations: list[dict],
                             shap_top: list[dict], creds: list[dict]) -> tuple[dict, dict | None]:
    """Build (score_row, optional alert_row) for a single scored account."""
    aid = row["account_id"]
    expl = build_explanations(row, name, row["misuse_class"], row["sharing_type"], rules,
                              deviations, shap_top, row["leak"], row["action"],
                              float(row["p_abuse"]), float(row["confidence"]))
    score_row = {
        "run_id": run_id, "account_id": aid, "p_abuse": float(row["p_abuse"]),
        "confidence": float(row["confidence"]), "priority": float(row["priority"]),
        "severity": row["severity"], "misuse_class": row["misuse_class"],
        "components_json": _json({k: row[k] for k in COMPONENT_COLS + ["p_fused", "p_supervised"]}),
        "features_json": _json({k: row[k] for k in feature_cols if k not in ("leak", "action")}),
    }
    if row["p_abuse"] < settings.alert_threshold:
        return score_row, None
    lk, act = row["leak"], row["action"]
    alert_row = {
        "alert_id": alert_id, "run_id": run_id, "account_id": aid,
        "created_at": created, "status": "open", "severity": row["severity"],
        "p_abuse": float(row["p_abuse"]), "confidence": float(row["confidence"]),
        "priority": float(row["priority"]), "misuse_class": row["misuse_class"],
        "sharing_type": row["sharing_type"], "seats": int(row["seats"]),
        "est_humans": float(row["est_humans_mid"]), "est_humans_low": float(row["est_humans_low"]),
        "est_humans_high": float(row["est_humans_high"]),
        "leakage_p10": lk["p10"], "leakage_p50": lk["p50"], "leakage_p90": lk["p90"],
        "expected_leakage": lk["expected"], "recoverable": round(lk["expected"] * act["conversion"], 2),
        "pipeline_value": lk["pipeline"], "action_code": act["action_code"], "action_ev": act["action_ev"],
        "alt_action_code": act["alt_action_code"], "alt_action_ev": act["alt_action_ev"],
        "requires_approval": bool(act["requires_approval"]), "approved_by": None,
        "reason_codes_json": _json(list(rules.values())),
        "explanation_json": _json({**expl, "leakage": lk, "action": act}),
        "evidence_json": _json(_evidence(row, creds)),
    }
    return score_row, alert_row


def _finalize_account_outcomes(df: pd.DataFrame, rules: dict[str, dict], as_of: datetime) -> pd.DataFrame:
    """Attach confidence, severity, misuse_class, leakage, action, and priority to scored rows."""
    df["confidence"] = df.apply(confidence, axis=1)
    df["severity"] = [severity(p, c) for p, c in zip(df["p_abuse"], df["confidence"])]
    df["misuse_class"] = [misuse_class(rules[a]) for a in df["account_id"]]
    df["sharing_type"] = [sharing_type(r, rules[r["account_id"]]) if cls == "sharing" else None
                          for (_, r), cls in zip(df.iterrows(), df["misuse_class"])]
    leaks, actions = [], []
    for _, row in df.iterrows():
        lk = leakage(row, row["misuse_class"], float(row["p_abuse"]), as_of)
        recover = lk["pipeline"] if row["misuse_class"] == "piracy" and lk["p50"] == 0 else lk["p50"]
        days = int((row["renewal_date"] - as_of).days) if pd.notna(row["renewal_date"]) else 365
        if row["license_model"] == "trial":
            days = 365
        act = recommend(row["misuse_class"], row["sharing_type"], float(row["p_abuse"]), recover,
                        float(row["arr"]), days, industry=row.get("industry"),
                        size_band=row.get("size_band"), tier=row.get("tier"))
        leaks.append(lk)
        actions.append(act)
    df["leak"] = leaks
    df["action"] = actions
    df["value_at_stake"] = [lk["value_at_stake"] for lk in leaks]
    df["priority"] = (df["p_abuse"] * df["value_at_stake"].clip(lower=50) * df["confidence"]).round(2)
    return df


def run_pipeline(engine=None, seed: int = 7, log_mlflow: bool = True) -> dict:
    engine = engine or db.get_engine()
    started = time.time()
    inputs = load_inputs(engine)
    if inputs["events"].empty:
        raise RuntimeError("No events in the database. Run `python -m licenseguard.cli generate` first.")
    df, side = score_accounts(inputs, seed=seed)

    with engine.connect() as conn:
        n_runs = conn.execute(select(func.count()).select_from(db.runs)).scalar() or 0
    created = datetime.now(timezone.utc).replace(tzinfo=None).replace(microsecond=0)
    run_id = f"run-{n_runs + 1:03d}"
    names = inputs["accounts"].set_index("account_id")["name"].to_dict()

    score_rows, alert_rows = [], []
    feature_cols = list(df.columns)
    for _, row in df.sort_values("priority", ascending=False).iterrows():
        aid = row["account_id"]
        shap_top = (side["sup"].shap_top.get(aid) if side["sup"] is not None else None) or \
            side["unsup"].shap_top.get(aid, [])
        next_alert_id = f"LG-{n_runs + 1:03d}-{len(alert_rows) + 1:04d}"
        s_row, a_row = _score_and_alert_records(
            row, feature_cols, run_id, next_alert_id, created, names.get(aid, aid),
            side["rules"][aid], side["deviations"].get(aid, []), shap_top, side["credentials"].get(aid, []),
        )
        score_rows.append(s_row)
        if a_row is not None:
            alert_rows.append(a_row)

    db.write_df(pd.DataFrame(score_rows), "scores", engine)
    db.write_df(pd.DataFrame(alert_rows), "alerts", engine)

    metrics = {}
    truth = inputs["accounts"]
    if "is_abuse" in truth and truth["is_abuse"].notna().any():
        metrics = evaluate(df[["account_id", "p_abuse", "priority", "severity"]], truth,
                           settings.alert_threshold, settings.analyst_capacity_k)
    summary = {
        "run_id": run_id, "phase": side["phase"], "labels": side["labels"], "accounts": int(len(df)),
        "alerts": len(alert_rows),
        "expected_leakage": round(float(sum(a["expected_leakage"] for a in alert_rows)), 2),
        "recoverable": round(float(sum(a["recoverable"] for a in alert_rows)), 2),
        "pipeline": round(float(sum(a["pipeline_value"] for a in alert_rows)), 2),
        "seconds": round(time.time() - started, 1), "metrics": metrics,
    }
    db.insert_row(db.runs, {"run_id": run_id, "created_at": created, "phase": side["phase"],
                            "n_accounts": int(len(df)), "metrics_json": _json(summary)}, engine)
    if log_mlflow:
        _log_mlflow(summary, side)
    return summary


def score_single_account(account_id: str, engine=None, run_id: str | None = None) -> dict:
    """Fast incremental L1+L4 scoring for a single live account (<1s)."""
    engine = engine or db.get_engine()
    started = time.time()
    accounts = db.read_df("SELECT * FROM accounts WHERE account_id = :a", engine, {"a": account_id})
    licenses = db.read_df("SELECT * FROM licenses WHERE account_id = :a", engine, {"a": account_id})
    if accounts.empty or licenses.empty:
        raise ValueError(f"Account or license not found for {account_id}")
    accounts["renewal_date"] = pd.to_datetime(accounts["renewal_date"])

    cols = ", ".join(EVENT_COLS)
    events = db.read_df(f"SELECT {cols} FROM events WHERE account_id = :a", engine, {"a": account_id})
    if events.empty:
        raise ValueError(f"No events found for {account_id}")
    events["ts"] = pd.to_datetime(events["ts"])
    for c in BOOL_COLS:
        if c in events:
            events[c] = events[c].fillna(False).astype(bool)

    envs = db.read_df("SELECT account_id, env_type FROM environments WHERE account_id = :a", engine, {"a": account_id})
    disp = db.read_df("SELECT * FROM dispositions WHERE account_id = :a", engine, {"a": account_id})
    if not disp.empty and "env_type" in disp:
        extra = disp[(disp["label"] == "benign_explained") & disp["env_type"].notna()][["account_id", "env_type"]]
        envs = pd.concat([envs, extra], ignore_index=True)

    as_of = events["ts"].max().to_pydatetime()
    fs = build_features(events, licenses, accounts, envs)
    df = fs.accounts

    # Lightweight cross-account fingerprint / trial check against full events table
    fps = [x for x in events["fp_hash"].dropna().unique().tolist() if x]
    linked_accts: set[str] = set()
    fp_shared = 0
    if fps:
        with engine.connect() as conn:
            other = conn.execute(
                select(db.events.c.account_id).distinct().where(
                    db.events.c.fp_hash.in_(fps), db.events.c.account_id != account_id
                )
            ).scalars().all()
        linked_accts = set(other)
        fp_shared = len(linked_accts)

    df["fp_shared_accounts"] = fp_shared
    df["linked_trials"] = fp_shared if licenses.iloc[0]["license_model"] == "trial" else 0
    df["community_size"] = 1 + len(linked_accts)
    df["linked_accounts"] = [sorted(linked_accts)[:10]]

    row0 = df.iloc[0]
    rules = {account_id: evaluate_rules(row0)}
    comp = fuse(rules[account_id], graph_score(row0), 0.0, 0.0, benign_context(row0))
    for k, v in comp.items():
        df[k] = v
    df["p_abuse"] = df["p_fused"]
    df["p_supervised"] = np.nan
    df = _finalize_account_outcomes(df, rules, as_of)

    created = datetime.now(timezone.utc).replace(tzinfo=None).replace(microsecond=0)
    run_id = run_id or db.latest_run_id(engine)
    if run_id is None:
        run_id = "run-001"
        db.insert_row(db.runs, {"run_id": run_id, "created_at": created, "phase": "unsupervised",
                                "n_accounts": 1, "metrics_json": _json({"run_id": run_id, "accounts": 1})}, engine)

    with engine.connect() as conn:
        existing_aid = conn.execute(
            select(db.alerts.c.alert_id).where(db.alerts.c.run_id == run_id, db.alerts.c.account_id == account_id)
        ).scalar()
        n_alerts = conn.execute(select(func.count()).select_from(db.alerts).where(db.alerts.c.run_id == run_id)).scalar() or 0
    run_suffix = run_id.split("-")[-1]
    alert_id = existing_aid or f"LG-{run_suffix}-{n_alerts + 1:04d}"

    row = df.iloc[0]
    s_row, a_row = _score_and_alert_records(
        row, list(df.columns), run_id, alert_id, created, str(accounts.iloc[0]["name"] or account_id),
        rules[account_id], [], [], fs.credentials.get(account_id, []),
    )
    with engine.begin() as conn:
        conn.execute(delete(db.scores).where(db.scores.c.run_id == run_id, db.scores.c.account_id == account_id))
        conn.execute(delete(db.alerts).where(db.alerts.c.run_id == run_id, db.alerts.c.account_id == account_id))
    db.insert_row(db.scores, s_row, engine)
    if a_row is not None:
        db.insert_row(db.alerts, a_row, engine)

    return {
        "run_id": run_id,
        "account_id": account_id,
        "p_abuse": float(row["p_abuse"]),
        "confidence": float(row["confidence"]),
        "severity": row["severity"],
        "misuse_class": row["misuse_class"],
        "alerted": a_row is not None,
        "alert_id": a_row["alert_id"] if a_row is not None else None,
        "action_code": a_row["action_code"] if a_row is not None else "A0",
        "expected_leakage": float(a_row["expected_leakage"]) if a_row is not None else 0.0,
        "seconds": round(time.time() - started, 2),
    }


def _log_mlflow(summary: dict, side: dict) -> None:
    try:
        import os
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow
        from .config import FUSION_WEIGHTS
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment("licenseguard")
        with mlflow.start_run(run_name=summary["run_id"]):
            mlflow.log_params({"phase": summary["phase"], "labels": summary["labels"],
                               "alert_threshold": settings.alert_threshold, "benign_beta": settings.benign_beta,
                               **{f"w_{k}": v for k, v in FUSION_WEIGHTS.items()}})
            flat = {k: v for k, v in summary.items() if isinstance(v, (int, float))}
            flat.update({k: v for k, v in summary.get("metrics", {}).items() if isinstance(v, (int, float))})
            mlflow.log_metrics({k: float(v) for k, v in flat.items()})
    except Exception as exc:  # tracking must never break detection
        log.warning("MLflow logging skipped: %s", exc)
