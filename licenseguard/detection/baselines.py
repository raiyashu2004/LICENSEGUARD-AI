"""L2: behavioural baselines against peer cohorts (UEBA style).

Each account is compared with accounts on the same product, licence model and size
band using a robust z-score (median / MAD with a per-feature floor). Small cohorts
fall back to product + licence model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# feature -> (minimum scale, human label)
BASELINE_FEATURES = {
    "devices_per_cred_max": (0.75, "devices per login"),
    "humans_ratio": (0.25, "people per seat"),
    "span_p90_max": (1.5, "hours active per day"),
    "handoffs_per_30d": (3.0, "hand-offs per 30 days"),
    "cities_7d_max": (0.75, "cities per week"),
    "divergence_max": (0.12, "feature-mix difference between devices"),
    "overlap_ratio": (0.03, "share of time with overlapping sessions"),
    "impossible_travel": (1.5, "impossible-travel events"),
    "active_nodes_ratio": (0.3, "active machines per licensed node"),
    "unentitled_share": (0.03, "share of unentitled feature use"),
    "checksum_fail_rate": (0.05, "integrity-check failure rate"),
    "foreign_domains": (1.0, "unrelated e-mail domains"),
}
MIN_COHORT = 15


def baseline_scores(df: pd.DataFrame) -> tuple[pd.Series, dict[str, list[dict]]]:
    """Return (score per account, top deviations per account)."""
    coarse = df["product_id"] + "|" + df["license_model"]
    sizes = df.groupby("cohort")["account_id"].transform("count")
    group = np.where(sizes >= MIN_COHORT, df["cohort"], coarse)
    scores = pd.Series(0.0, index=df.index)
    devs: dict[str, list[dict]] = {}
    z_cols = {}
    for feat, (floor, _) in BASELINE_FEATURES.items():
        x = df[feat].astype(float)
        med = x.groupby(group).transform("median")
        mad = (x - med).abs().groupby(group).transform("median") * 1.4826
        scale = np.maximum(mad, floor)
        z_cols[feat] = ((x - med) / scale, med)
    for i in df.index:
        best, rows = 0.0, []
        for feat, (z, med) in z_cols.items():
            zi = float(z.at[i])
            s = float(np.clip((zi - 3.0) / 6.0, 0, 1))
            if zi >= 3.0:
                rows.append({"feature": feat, "label": BASELINE_FEATURES[feat][1], "value": float(df.at[i, feat]),
                             "cohort_median": float(med.at[i]), "z": round(zi, 1)})
            best = max(best, s)
        scores.at[i] = best
        devs[df.at[i, "account_id"]] = sorted(rows, key=lambda r: -r["z"])[:5]
    return scores, devs
