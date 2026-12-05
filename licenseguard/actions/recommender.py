"""Next-best-action engine.

Graduated ladder A0-A7. For every action allowed for the misuse class we compute

    EV(a) = P * recover * conv_a  -  (1 - P) * (churn_a * ARR + goodwill_a)  -  opcost_a

and pick the highest, subject to guardrails:
* A5-A7 always need human approval;
* no technical enforcement (A5) for accounts above the ARR limit or close to renewal.
Conversion and churn rates start as expert priors; in production they are learned
from outcomes recorded in the CRM.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..config import settings


@dataclass(frozen=True)
class Action:
    code: str
    name: str
    owner: str
    conv: float
    churn: float
    goodwill: float
    opcost: float
    approval: bool = False


ACTIONS = {a.code: a for a in [
    Action("A0", "Monitor and collect more evidence", "System", 0.0, 0.0, 0.0, 0.0),
    Action("A1", "In-product upgrade nudge", "Growth", 0.15, 0.002, 50.0, 10.0),
    Action("A2", "Customer-success usage review", "Customer Success", 0.35, 0.01, 300.0, 300.0),
    Action("A3", "Sales-led seat true-up", "Sales", 0.62, 0.03, 800.0, 900.0),
    Action("A4", "Step-up verification of the login", "Security", 0.50, 0.02, 200.0, 150.0),
    Action("A5", "Technical control (cap, revoke device, re-key)", "Licensing Ops", 0.70, 0.10, 2000.0, 500.0,
           True),
    Action("A6", "Formal licence audit", "Compliance", 0.80, 0.15, 5000.0, 4000.0, True),
    Action("A7", "Legal escalation", "Legal", 0.60, 0.30, 10000.0, 15000.0, True),
]}

ALLOWED = {
    ("sharing", "business"): ["A1", "A2", "A3", "A6"],
    ("sharing", "casual"): ["A1", "A2"],
    ("sharing", "stolen"): ["A4", "A5"],
    "overuse": ["A1", "A2", "A3", "A6"],
    "abnormal_activation": ["A2", "A3", "A5", "A6"],
    "feature_overuse": ["A1", "A2", "A3", "A5"],
    "compliance_drift": ["A2", "A3", "A6"],
    "piracy": ["A2", "A5", "A6", "A7"],
    "trial_abuse": ["A1", "A5"],
    "anomalous_usage": ["A2"],
}

CLIENT_TIERS = {
    "defense_critical": "Defense & Critical Infrastructure",
    "strategic_enterprise": "Strategic Enterprise",
    "mid_market": "Mid-Market Commercial",
    "academic_research": "Academic & Research Institution",
    "smb_self_serve": "SMB & Self-Serve",
}


def resolve_client_tier(arr: float, industry: str | None = None, size_band: str | None = None,
                        tier: str | None = None) -> tuple[str, str]:
    """Resolve client tier / segment and display label based on account profile."""
    ind = (industry or "").lower()
    sb = (size_band or "").lower()
    if any(k in ind for k in ["defense", "security", "military", "critical"]):
        return "defense_critical", CLIENT_TIERS["defense_critical"]
    if tier == "academic" or any(k in ind for k in ["education", "academic", "university", "research"]):
        return "academic_research", CLIENT_TIERS["academic_research"]
    if arr >= settings.enforcement_arr_limit or sb in ("enterprise", "strategic") or (sb == "21+" and arr >= 25000):
        return "strategic_enterprise", CLIENT_TIERS["strategic_enterprise"]
    if arr >= 10000 or sb in ("6-20", "21+", "mid_market", "large"):
        return "mid_market", CLIENT_TIERS["mid_market"]
    return "smb_self_serve", CLIENT_TIERS["smb_self_serve"]


def recommend(cls: str, sharing_kind: str | None, p: float, recover: float, arr: float,
              days_to_renewal: int, client_tier: str | None = None, industry: str | None = None,
              size_band: str | None = None, tier: str | None = None, **kwargs) -> dict:
    if not client_tier:
        c_tier, c_tier_name = resolve_client_tier(arr, industry, size_band, tier)
    else:
        c_tier = client_tier
        c_tier_name = CLIENT_TIERS.get(c_tier, c_tier.replace("_", " ").title())

    allowed = ALLOWED.get((cls, sharing_kind or "business")) if cls == "sharing" else ALLOWED.get(cls, ["A2"])
    notes = []
    candidates = list(allowed)

    # Client-tier specific guardrails
    if c_tier == "defense_critical":
        if "A5" in candidates:
            candidates.remove("A5")
            notes.append("Defense / Critical Infrastructure: Technical lockout (A5) strictly suppressed to safeguard mission-critical continuity.")
        if "A7" in candidates:
            candidates.remove("A7")
            notes.append("Defense / Critical Infrastructure: Legal escalation suppressed; handled through defense compliance liaison.")
        if "A1" in candidates:
            candidates.remove("A1")
            notes.append("Defense / Critical Infrastructure: Automated in-product nudges disabled on operational defense systems.")
    elif c_tier == "strategic_enterprise":
        if "A5" in candidates:
            candidates.remove("A5")
            notes.append(f"Strategic Enterprise: Technical enforcement (A5) suppressed (ARR ${arr:,.0f}).")
        if "A1" in candidates and arr > 30000:
            candidates.remove("A1")
            notes.append("Strategic Enterprise: In-product nudges suppressed; route via Executive Review (A2/A3).")
    elif c_tier == "academic_research":
        if "A5" in candidates:
            candidates.remove("A5")
            notes.append("Academic / Research: Technical lockout suppressed in favor of academic liaison review.")

    # General ARR and renewal window guardrails
    if "A5" in candidates and (arr > settings.enforcement_arr_limit or
                               0 <= days_to_renewal <= settings.enforcement_renewal_days):
        candidates.remove("A5")
        notes.append(f"No technical enforcement: ARR ${arr:,.0f} or renewal in {days_to_renewal} days.")

    if cls == "trial_abuse":
        arr_basis = 0.0
    else:
        arr_basis = arr

    evs = {}
    for code in candidates:
        a = ACTIONS[code]
        # Churn factor adjusted for client profile
        churn_mult = 1.5 if c_tier in ("defense_critical", "strategic_enterprise") else 1.0
        evs[code] = p * recover * a.conv - (1 - p) * (a.churn * churn_mult * arr_basis + a.goodwill) - a.opcost

    evs["A0"] = 0.0
    ranked = sorted(evs.items(), key=lambda kv: -kv[1])
    best, best_ev = ranked[0]
    alt = next(((c, e) for c, e in ranked[1:] if c != "A0"), ("A0", 0.0))

    owner = ACTIONS[best].owner
    if c_tier == "defense_critical" and best in ("A2", "A6"):
        owner = "Defense Compliance / CISO Liaison"

    return {
        "action_code": best, "action_name": ACTIONS[best].name, "owner": owner,
        "action_ev": round(best_ev, 2), "requires_approval": ACTIONS[best].approval,
        "alt_action_code": alt[0], "alt_action_name": ACTIONS[alt[0]].name, "alt_action_ev": round(alt[1], 2),
        "conversion": ACTIONS[best].conv, "guardrail_notes": notes,
        "client_tier": c_tier, "client_tier_label": c_tier_name,
        "ev_table": {c: round(e, 2) for c, e in ranked},
    }
