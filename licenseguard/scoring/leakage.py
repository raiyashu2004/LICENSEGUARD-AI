"""Revenue-leakage estimation, priced from the vendor's price book.

* gross gap  : unpaid units x unit price x months left in the term (P10 / P50 / P90)
* expected   : P(abuse) x gross P50
* recoverable: expected x historical conversion of the recommended action
Piracy by people outside the customer is reported as sales *pipeline*, not leakage.
"""
from __future__ import annotations

from datetime import datetime

from .. import catalog


def months_remaining(renewal_date, as_of: datetime) -> float:
    if renewal_date is None:
        return 12.0
    days = (renewal_date - as_of).days
    return float(min(12.0, max(1.0, days / 30.0)))


def leakage(row, cls: str, p_abuse: float, as_of: datetime) -> dict:
    product = catalog.PRODUCTS[row["product_id"]]
    price = product["unit_price_month"]
    months = months_remaining(row["renewal_date"], as_of)
    seats = float(row["seats"])
    out = {"months_remaining": round(months, 1), "unit_price_month": price, "p10": 0.0, "p50": 0.0, "p90": 0.0,
           "pipeline": 0.0, "basis": ""}

    if cls == "sharing" and row["license_model"] in ("named_user",):
        gaps = [max(0.0, row[k] - seats) for k in ("est_humans_low", "est_humans_mid", "est_humans_high")]
        out.update(p10=gaps[0] * price * months, p50=gaps[1] * price * months, p90=gaps[2] * price * months,
                   basis=f"(people − {seats:.0f} seats) × ${price:.0f}/month × {months:.1f} months")
    elif cls == "overuse":
        gap = max(0.0, row["peak_concurrency"] - seats)
        gap95 = max(0.0, row["p95_daily_peak"] - seats)
        out.update(p10=gap95 * price * months, p50=(gap + gap95) / 2 * price * months, p90=gap * price * months,
                   basis=f"(peak concurrency − {seats:.0f} cap) × ${price:.0f}/month × {months:.1f} months")
    elif cls == "abnormal_activation":
        gap = max(0.0, max(row["active_nodes"], row["clone_family_max"]) - seats)
        out.update(p10=0.8 * gap * price * months, p50=gap * price * months, p90=gap * price * months,
                   basis=f"(active machines − {seats:.0f} nodes) × ${price:.0f}/month × {months:.1f} months")
    elif cls == "feature_overuse":
        upgrade = product["premium_upgrade_month"]
        users = float(row["unentitled_users"])
        out.update(p10=0.7 * users * upgrade * months, p50=users * upgrade * months,
                   p90=max(users, seats) * upgrade * months,
                   basis=f"{users:.0f} users × ${upgrade:.0f}/month premium upgrade × {months:.1f} months")
    elif cls == "piracy":
        orgs = float(row["foreign_domains"])
        pipe = orgs * price * 12 * catalog.PIRACY_CONVERSION_RATE
        out.update(pipeline=pipe, basis=f"{orgs:.0f} organisations × ${price * 12:.0f}/year × "
                                        f"{catalog.PIRACY_CONVERSION_RATE:.0%} expected conversion (pipeline)")
        if row["checksum_fail_rate"] >= 0.2 and orgs < 5:
            gap = seats
            out.update(p10=0.5 * gap * price * months, p50=gap * price * months, p90=gap * price * months,
                       basis="tampered client on paid seats")
    elif cls == "trial_abuse":
        linked = float(row.get("linked_trials", 0))
        value = catalog.TRIAL["conversion_value"] * catalog.TRIAL["expected_conversion_rate"]
        cost = catalog.TRIAL["compute_cost_per_trial"]
        out.update(p10=linked * value * 0.6 + linked * cost, p50=linked * value + linked * cost,
                   p90=linked * catalog.TRIAL["conversion_value"] * 0.5 + linked * cost,
                   basis=f"{linked:.0f} linked trials × ${value:.0f} lost conversion + ${cost:.0f} compute each")
    elif cls == "compliance_drift":
        tier = str(row.get("tier", "academic")).lower()
        paid_ratio = 0.15 if tier in ("academic", "student") else 0.0
        gap_per_unit = price * (1.0 - paid_ratio)
        active_units = max(float(seats), float(row.get("est_humans_mid", seats) if row["license_model"] == "named_user" else seats))
        p50 = active_units * gap_per_unit * months
        out.update(p10=round(0.7 * p50, 2), p50=round(p50, 2), p90=round(1.2 * p50, 2),
                   basis=f"{active_units:.0f} units × ${gap_per_unit:.0f}/month commercial gap × {months:.1f} months")

    for k in ("p10", "p50", "p90", "pipeline"):
        out[k] = round(float(out[k]), 2)
    out["expected"] = round(p_abuse * out["p50"], 2)
    out["expected_pipeline"] = round(p_abuse * out["pipeline"], 2)
    out["value_at_stake"] = round(max(out["expected"], out["expected_pipeline"]), 2)
    return out
