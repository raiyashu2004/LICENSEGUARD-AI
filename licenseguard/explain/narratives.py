"""Explanations for three audiences, built from the same evidence.

* analyst  : reason codes, cohort deviations, SHAP drivers, counterfactual
* sales    : plain summary, money at stake, suggested offer (no raw identifiers)
* customer : neutral, growth-led wording with options; never accusatory

All numbers are inserted by code from the evidence, so the text cannot contain a
figure that the detector did not produce.
"""
from __future__ import annotations

from .. import catalog

CLASS_LABEL = {
    "sharing": "Credential sharing",
    "overuse": "Concurrent-use overuse",
    "abnormal_activation": "Abnormal activations",
    "feature_overuse": "Feature overuse",
    "compliance_drift": "Compliance drift (purpose mismatch)",
    "piracy": "Piracy / key misuse",
    "trial_abuse": "Trial abuse",
    "anomalous_usage": "Unusual usage pattern",
}

FEATURE_LABEL = {
    "creds": "active logins", "devices_per_cred_max": "devices on one login",
    "devices_per_cred_mean": "average devices per login", "humans_ratio": "people per seat",
    "humans_over_seats": "people above paid seats", "max_concurrency_per_cred": "simultaneous sessions per login",
    "overlap_ratio": "time with overlapping sessions", "handoffs_per_30d": "device hand-offs per 30 days",
    "impossible_travel": "impossible-travel events", "span_p90_max": "hours active per day",
    "cities_7d_max": "cities per week", "divergence_max": "feature-mix difference between devices",
    "device_growth": "growth in devices", "peak_concurrency_ratio": "peak concurrency vs cap",
    "denied_rate": "denied checkouts", "active_nodes_ratio": "machines per licensed node",
    "clone_family_max": "VM clones of one image", "activations_per_day_max": "activations per day",
    "unentitled_share": "unentitled feature use", "checksum_fail_rate": "integrity-check failures",
    "no_heartbeat_rate": "sessions without heartbeat", "foreign_domains": "unrelated e-mail domains",
    "foreign_countries": "other countries", "sessions_per_seat_day": "sessions per seat per day",
    "share_terminal_server": "terminal-server share", "share_machine": "machine (CI) share",
    "share_vpn": "VPN share", "share_hosting": "cloud-network share", "s_rule_hard": "hard rule score",
    "s_rule_soft": "behaviour rule score", "s_graph": "graph score", "s_ml": "anomaly-model score",
    "s_baseline": "peer-baseline score", "benign_context": "benign context",
}


def _money(x: float) -> str:
    return f"${x / 1000:,.1f}k" if abs(x) >= 1000 else f"${x:,.0f}"


def counterfactual(row, rules: dict) -> str:
    seats = int(row["seats"])
    if "RC_HUMANS_OVER_SEATS" in rules:
        return (f"The seat-sharing rule would clear if the estimated number of people fell to "
                f"{seats + max(1, int(0.25 * seats))} or fewer, or if {int(row['est_humans_low'])} seats were licensed.")
    if "RC_UNENTITLED_FEATURE" in rules:
        return "The alert would clear if the account moved to the premium tier or stopped using premium modules."
    if "RC_COMPLIANCE_DRIFT" in rules:
        return ("The alert would clear if workloads aligned with the declared license purpose (e.g. academic/non-production) "
                "or if the account transitioned to a standard commercial license.")
    if "RC_CLONE_FAMILY" in rules or "RC_NODES_OVER_ENTITLED" in rules:
        return f"The alert would clear if no more than {seats} machines ran the product."
    if "RC_KEY_LEAK" in rules:
        return "The alert would clear if the key were used only by the customer's own domain."
    if "RC_TRIAL_RECYCLING" in rules:
        return "The alert would clear if the trial did not share a device or card with other trials."
    if "RC_CONCURRENCY_OVER_CAP" in rules:
        return f"The alert would clear if peak concurrency stayed at or below {seats}."
    return "No single rule fired; the score comes from multivariate anomaly models and peer comparison."


def build_explanations(row, name: str, cls: str, kind: str | None, rules: dict, deviations: list[dict],
                       shap_top: list[dict], leak: dict, action: dict, p: float, conf: float) -> dict:
    reasons = sorted(rules.values(), key=lambda r: -r["severity"])
    seats = int(row["seats"])
    label = CLASS_LABEL.get(cls, cls)
    analyst = {
        "headline": f"{label} — P(abuse) {p:.2f}, confidence {conf:.2f}",
        "reason_codes": [{"code": r["code"], "title": r["title"], "detail": r["detail"],
                          "severity": r["severity"], "hard": r["hard"]} for r in reasons],
        "cohort_deviations": deviations,
        "model_drivers": [{"feature": d["feature"], "label": FEATURE_LABEL.get(d["feature"], d["feature"]),
                           "value": d["value"], "contribution": d["shap"]} for d in shap_top],
        "benign_checks": _benign_checks(row),
        "counterfactual": counterfactual(row, rules),
    }

    value = leak["value_at_stake"]
    if cls == "sharing":
        sales_summary = (f"{name} appears to have about {row['est_humans_mid']:.0f} people working on {seats} "
                         f"seat(s) of {catalog.PRODUCTS[row['product_id']]['name']}. Usage has grown beyond the current plan.")
        offer = f"Offer a {max(1, int(round(row['est_humans_low'] - seats)))}-seat expansion at renewal pricing."
        customer = (f"Hi, we noticed your team's use of {catalog.PRODUCTS[row['product_id']]['name']} has grown beyond your current "
                    f"{seats} seat(s). To keep everyone working smoothly, we can add seats or move you to a team "
                    f"plan. Would a quick call this week help?")
    elif cls == "feature_overuse":
        sales_summary = (f"{name} uses premium modules ({', '.join(row['unentitled_features'])}) that are not in "
                         f"their {row['tier']} plan.")
        offer = f"Offer the premium tier for {int(row['unentitled_users']) or seats} user(s)."
        customer = ("Hi, your team has been working with modules that are part of our premium tier. We'd be happy "
                    "to set up a premium plan or a short trial so you keep access without interruption.")
    elif cls == "abnormal_activation":
        sales_summary = (f"{name} runs the product on {max(row['active_nodes'], row['clone_family_max']):.0f} "
                         f"machines with {seats} node licence(s).")
        offer = "Offer a node pack or a site licence sized to their render farm."
        customer = ("Hi, your rendering setup has grown to more machines than your current node licences cover. "
                    "We can size a node pack or a site licence that fits how you work now.")
    elif cls == "overuse":
        sales_summary = f"{name} peaked at {row['peak_concurrency']} concurrent users on a {seats}-seat pool."
        offer = "Offer additional concurrent seats."
        customer = ("Hi, your team regularly needs more concurrent seats than your pool provides. We can add "
                    "seats so nobody has to wait for a licence.")
    elif cls == "piracy":
        sales_summary = (f"The licence key of {name} is being used by {row['foreign_domains']} unrelated "
                         f"organisations. These organisations are potential new customers.")
        offer = "Re-key the customer's licence and contact the resolved organisations with a licensing offer."
        customer = ("Hi, as part of routine licence hygiene we're issuing you a new licence key. Your team's "
                    "access won't change; we'll walk you through the switch.")
    elif cls == "compliance_drift":
        declared = row.get("purpose", row.get("tier", "academic"))
        sales_summary = (f"{name} is licensed for '{declared}' use, but observed telemetry demonstrates "
                         f"commercial production workloads ({row.get('share_corporate', 0):.0%} corporate traffic).")
        offer = "Transition account to a commercial production agreement."
        customer = (f"Hi, our licensing telemetry indicates your usage of {catalog.PRODUCTS[row['product_id']]['name']} "
                    f"is supporting active production workloads beyond your current {declared} terms. "
                    f"We'd love to help you transition smoothly to a full commercial license.")
    elif cls == "trial_abuse":
        sales_summary = f"This trial is linked to {row.get('linked_trials', 0):.0f} earlier trials from the same device or card."
        offer = "Convert with a paid starter plan instead of another trial."
        customer = ("Hi, it looks like you've had a good look at the product already. We'd like to offer a starter "
                    "plan so you can keep your work going.")
    else:
        sales_summary = f"{name} shows an unusual usage pattern compared with similar customers."
        offer = "Review usage with the customer."
        customer = "Hi, we'd love to hear how your team is using the product and whether your plan still fits."

    sales = {
        "summary": sales_summary,
        "money": f"Expected leakage {_money(leak['expected'])} (range {_money(leak['p10'])}–{_money(leak['p90'])})"
                 + (f"; pipeline {_money(leak['pipeline'])}" if leak["pipeline"] else ""),
        "talking_points": [r["title"] for r in reasons[:3]],
        "suggested_offer": offer,
        "recommended_action": f"{action['action_code']} · {action['action_name']} (EV {_money(action['action_ev'])})",
    }
    return {"analyst": analyst, "sales": sales, "customer": {"message": customer},
            "value_at_stake": value}


def _benign_checks(row) -> list[str]:
    checks = []
    checks.append("Terminal server / VDI sessions: " + (f"{row['share_terminal_server']:.0%}"
                                                       if row["share_terminal_server"] else "none"))
    checks.append("CI / headless machine sessions: " + (f"{row['share_machine']:.0%}"
                                                        if row["share_machine"] else "none"))
    checks.append("VPN sessions: " + (f"{row['share_vpn']:.0%}" if row["share_vpn"] else "none"))
    checks.append("Declared environments: " + (", ".join(row["declared_env"]) if row["declared_env"] else "none"))
    return checks
