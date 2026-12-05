"""Evaluation against ground truth (synthetic data) and analyst labels.

Ground-truth persona labels exist only in the synthetic demo. In production the same
metrics are computed from analyst dispositions and CRM outcomes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .generator.synthetic import ABUSE_PERSONAS, LOOKALIKE_PERSONAS


def evaluate(scored: pd.DataFrame, truth: pd.DataFrame, threshold: float, k: int = 50) -> dict:
    df = scored.merge(truth[["account_id", "persona", "is_abuse"]], on="account_id", how="left")
    df["is_abuse"] = df["is_abuse"].fillna(False).astype(bool)
    df["alerted"] = df["p_abuse"] >= threshold
    bench = df[df["persona"].fillna("") != "live_telemetry"]
    if bench.empty:
        bench = df
    n_bench_alerts = int(bench["alerted"].sum())
    n_alerts = int(df["alerted"].sum())
    ranked = bench.sort_values("priority", ascending=False)
    k_eff = min(k, max(1, n_bench_alerts))
    p_at_k = float(ranked.head(k_eff)["is_abuse"].mean())
    tp = int((bench["alerted"] & bench["is_abuse"]).sum())
    precision = tp / n_bench_alerts if n_bench_alerts else 0.0
    recall = tp / max(1, int(bench["is_abuse"].sum()))
    look = bench[bench["persona"].isin(LOOKALIKE_PERSONAS)]
    fp_lookalike = float(look["alerted"].mean()) if len(look) else 0.0
    normal = bench[bench["persona"].isin(["normal", "benign_trial", "benign_academic"])]
    fp_normal = float(normal["alerted"].mean()) if len(normal) else 0.0
    high = bench[bench["severity"].isin(["high", "critical"])]
    per_persona = (df.groupby("persona")
                     .agg(accounts=("account_id", "count"), alerted=("alerted", "sum"),
                          mean_p=("p_abuse", "mean"))
                     .assign(alert_rate=lambda x: (x["alerted"] / x["accounts"]).round(3),
                             mean_p=lambda x: x["mean_p"].round(3))
                     .reset_index())
    per_persona["group"] = np.where(
        per_persona["persona"].isin(ABUSE_PERSONAS), "abuse",
        np.where(per_persona["persona"].isin(LOOKALIKE_PERSONAS), "look-alike",
                 np.where(per_persona["persona"] == "live_telemetry", "live", "ordinary")),
    )
    return {
        "accounts": int(len(df)),
        "alerts": n_alerts,
        "alerts_per_1000_accounts": round(1000 * n_alerts / max(1, len(df)), 1),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "precision_at_k": round(p_at_k, 3),
        "k": int(k_eff),
        "high_or_critical": int(len(high)),
        "precision_high_or_critical": round(float(high["is_abuse"].mean()) if len(high) else 0.0, 3),
        "false_positive_rate_lookalikes": round(fp_lookalike, 3),
        "false_positive_rate_ordinary": round(fp_normal, 3),
        "abuse_personas_caught": int(per_persona[(per_persona.group == "abuse") & (per_persona.alerted > 0)].shape[0]),
        "abuse_personas_total": int((per_persona.group == "abuse").sum()),
        "per_persona": per_persona.to_dict(orient="records"),
    }
