"""Risk-score fusion, confidence, severity and misuse class.

Phase 1 (no labels): weighted noisy-OR

    R = 1 - prod_i (1 - w_i * s_i)

Hard evidence (entitlement and integrity rules, graph links) is taken as is. Soft,
behavioural evidence (soft rules, ML, baselines) is discounted for benign context:

    s_soft <- s_soft * (1 - beta * benign_context)

Confidence C = data completeness x telemetry trust. Priority = P(abuse) x value x C.
"""
from __future__ import annotations

import numpy as np

from ..config import FUSION_WEIGHTS, SEVERITY_BANDS, settings

CLASS_ORDER = ["trial_abuse", "piracy", "abnormal_activation", "compliance_drift", "feature_overuse", "overuse", "sharing"]


def benign_context(row) -> float:
    declared = set(row.get("declared_env") or [])
    score = max(float(row["share_terminal_server"]), float(row["share_machine"]), 0.8 * float(row["share_vpn"]),
                0.6 * float(row["share_hosting"]))
    if declared & {"vdi", "ci", "vpn", "travel", "lab"}:
        score = max(score, 0.8)
    return float(np.clip(score, 0, 1))


def noisy_or(terms: list[tuple[float, float]]) -> float:
    prod = 1.0
    for w, s in terms:
        prod *= 1.0 - float(np.clip(w * s, 0, 1))
    return 1.0 - prod


def fuse(rules: dict, s_graph: float, s_ml: float, s_baseline: float, benign: float,
         beta: float | None = None) -> dict:
    beta = settings.benign_beta if beta is None else beta
    discount = 1.0 - beta * benign
    hard = [r["severity"] for r in rules.values() if r["hard"]]
    soft = [r["severity"] for r in rules.values() if not r["hard"]]
    terms = [(FUSION_WEIGHTS["rule"], s) for s in hard]
    terms += [(FUSION_WEIGHTS["rule"], s * discount) for s in soft]
    terms += [(FUSION_WEIGHTS["graph"], s_graph),
              (FUSION_WEIGHTS["ml"], s_ml * discount),
              (FUSION_WEIGHTS["baseline"], s_baseline * discount)]
    return {
        "p_fused": round(noisy_or(terms), 4),
        "s_rule_hard": max(hard, default=0.0),
        "s_rule_soft": max(soft, default=0.0),
        "s_graph": round(s_graph, 4), "s_ml": round(s_ml, 4), "s_baseline": round(s_baseline, 4),
        "benign_context": round(benign, 3),
    }


def confidence(row) -> float:
    days_needed = 10 if row["license_model"] == "trial" else 20
    completeness = min(1.0, float(row["active_days"]) / days_needed)
    trust = float(row.get("sig_ok_rate", 1.0))
    return round(completeness * (0.7 + 0.3 * trust), 3)


def severity(p: float, conf: float) -> str:
    for cut, name in SEVERITY_BANDS:
        if p >= cut:
            if name == "critical" and conf <= 0.7:
                return "high"
            return name
    return "low"


def misuse_class(rules: dict) -> str:
    if not rules:
        return "anomalous_usage"
    best: dict[str, float] = {}
    for r in rules.values():
        cls = r["misuse_class"]
        # tampering alone is piracy; tampering that unlocks modules is feature overuse
        if r["code"] in ("RC_TAMPERED_CLIENT", "RC_MISSING_HEARTBEAT") and "RC_UNENTITLED_FEATURE" in rules:
            cls = "feature_overuse"
        weight = r["severity"] + (0.2 if r["hard"] else 0.0)
        best[cls] = max(best.get(cls, 0.0), weight)
    top = max(best.values())
    for cls in CLASS_ORDER:
        if best.get(cls, -1) >= top - 1e-9:
            return cls
    return max(best, key=best.get)


def sharing_type(row, rules: dict) -> str | None:
    if "RC_GEO_VELOCITY" in rules and row["humans_over_seats"] <= 1 and row["foreign_countries"] >= 1:
        return "stolen"
    if row["device_growth"] >= 2 or row["humans_over_seats"] >= 2:
        return "business"
    return "casual"
