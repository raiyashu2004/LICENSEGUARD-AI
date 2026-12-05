"""L1: deterministic entitlement and policy rules.

Each rule returns a severity in [0, 1] and a human-readable reason. *Hard* rules are
facts about entitlement or integrity and are never discounted for benign context.
*Soft* rules are behavioural and are discounted when the account runs VDI, CI or VPN
environments.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Rule:
    code: str
    title: str
    misuse_class: str
    hard: bool


RULES = {r.code: r for r in [
    Rule("RC_HUMANS_OVER_SEATS", "More people than paid seats", "sharing", False),
    Rule("RC_DEVICES_PER_CRED", "Many devices on one login", "sharing", False),
    Rule("RC_STAGGERED_HANDOFF", "Repeated device hand-offs within 5 minutes", "sharing", False),
    Rule("RC_GEO_VELOCITY", "Impossible travel between sessions", "sharing", False),
    Rule("RC_MULTI_CITY", "One login used from several cities in a week", "sharing", False),
    Rule("RC_LONG_ACTIVE_DAY", "Login active longer than one person's working day", "sharing", False),
    Rule("RC_CONCURRENCY_OVER_CAP", "Concurrent use above the licensed cap", "overuse", True),
    Rule("RC_CLONE_FAMILY", "Cloned virtual machines on a node-locked licence", "abnormal_activation", True),
    Rule("RC_NODES_OVER_ENTITLED", "More active machines than licensed nodes", "abnormal_activation", True),
    Rule("RC_ACTIVATION_BURST", "Burst of activations in one day", "abnormal_activation", True),
    Rule("RC_FINGERPRINT_REUSE", "Same device fingerprint on several accounts", "abnormal_activation", True),
    Rule("RC_UNENTITLED_FEATURE", "Use of modules not in the entitlement", "feature_overuse", True),
    Rule("RC_TAMPERED_CLIENT", "Client integrity checks failing", "piracy", True),
    Rule("RC_MISSING_HEARTBEAT", "Sessions without licence heartbeats", "piracy", True),
    Rule("RC_KEY_LEAK", "Licence key used by unrelated organisations", "piracy", True),
    Rule("RC_TRIAL_RECYCLING", "Repeated trials from the same device or card", "trial_abuse", True),
    Rule("RC_COMPLIANCE_DRIFT", "Usage drifts outside authorized license purpose / tier", "compliance_drift", True),
]}


def _sev(x: float, lo: float, hi: float, floor: float = 0.5) -> float:
    """Map x in [lo, hi] onto severity [floor, 1]."""
    if x < lo:
        return 0.0
    return float(np.clip(floor + (1 - floor) * (x - lo) / max(1e-9, hi - lo), floor, 1.0))


def evaluate_rules(row: pd.Series) -> dict[str, dict]:
    fired: dict[str, dict] = {}
    seat_like = row["license_model"] in ("named_user", "trial")

    def fire(code: str, severity: float, detail: str) -> None:
        if severity > 0:
            fired[code] = {"code": code, "title": RULES[code].title, "severity": round(float(severity), 3),
                           "detail": detail, "hard": RULES[code].hard,
                           "misuse_class": RULES[code].misuse_class}

    seats = int(row["seats"])
    if seat_like:
        over = row["est_humans_low"] - seats
        if over >= max(2, 0.25 * seats):
            fire("RC_HUMANS_OVER_SEATS", _sev(over / max(1, seats), 0.25, 1.5, 0.6),
                 f"An estimated {row['est_humans_mid']:.0f} people (range {row['est_humans_low']:.0f}–"
                 f"{row['est_humans_high']:.0f}) use {seats} paid seat(s).")
        if row["devices_per_cred_max"] >= 4:
            fire("RC_DEVICES_PER_CRED", _sev(row["devices_per_cred_max"], 4, 10, 0.45),
                 f"One login was used on {row['devices_per_cred_max']:.0f} personal devices.")
        if row["handoffs_per_30d"] >= 10:
            fire("RC_STAGGERED_HANDOFF", _sev(row["handoffs_per_30d"], 10, 60, 0.6),
                 f"{row['handoffs_per_30d']:.0f} hand-offs per 30 days: a session ends on one device and the "
                 f"same login starts on another device within 5 minutes.")
        if row["impossible_travel"] >= 3:
            fire("RC_GEO_VELOCITY", _sev(row["impossible_travel"], 3, 40, 0.6),
                 f"{row['impossible_travel']:.0f} consecutive sessions were too far apart to travel between "
                 f"(> 900 km/h), excluding VPN and cloud networks.")
        if row["cities_7d_max"] >= 3:
            fire("RC_MULTI_CITY", _sev(row["cities_7d_max"], 3, 6, 0.45),
                 f"One login was used from {row['cities_7d_max']:.0f} cities within a single week.")
        if row["span_p90_max"] >= 15:
            fire("RC_LONG_ACTIVE_DAY", _sev(row["span_p90_max"], 15, 22, 0.45),
                 f"On busy days one login is active for {row['span_p90_max']:.1f} hours.")
    if row["license_model"] == "floating" and row["peak_concurrency"] > seats:
        fire("RC_CONCURRENCY_OVER_CAP", 0.9,
             f"Peak concurrency {row['peak_concurrency']} exceeds the licensed {seats} seats.")
    if row["license_model"] == "node_locked":
        if row["clone_family_max"] >= 3 and row["clone_family_max"] > seats:
            fire("RC_CLONE_FAMILY", _sev(row["clone_family_max"] - seats, 1, 12, 0.7),
                 f"{row['clone_family_max']:.0f} virtual machines share one hardware image but have different "
                 f"VM identifiers; {seats} node(s) are licensed.")
        if row["active_nodes"] > seats:
            fire("RC_NODES_OVER_ENTITLED", _sev(row["active_nodes"] - seats, 1, 10, 0.6),
                 f"{row['active_nodes']} distinct machines ran the product; {seats} node(s) are licensed.")
    if row["activations_per_day_max"] >= 6:
        fire("RC_ACTIVATION_BURST", _sev(row["activations_per_day_max"], 6, 20, 0.5),
             f"{row['activations_per_day_max']:.0f} activations on a single day.")
    if row.get("fp_shared_accounts", 0) >= 2 and row["license_model"] != "trial":
        fire("RC_FINGERPRINT_REUSE", 0.7,
             f"A device fingerprint from this account appears on {row['fp_shared_accounts']:.0f} other accounts.")
    if row["unentitled_calls"] >= 20 and row["unentitled_share"] >= 0.05:
        feats = ", ".join(row["unentitled_features"]) or "premium modules"
        fire("RC_UNENTITLED_FEATURE", _sev(row["unentitled_share"], 0.05, 0.4, 0.7),
             f"{row['unentitled_calls']} calls ({row['unentitled_share']:.0%} of feature use) to modules not in "
             f"the {row['tier']} entitlement: {feats}.")
    if row["checksum_fail_rate"] >= 0.2:
        fire("RC_TAMPERED_CLIENT", _sev(row["checksum_fail_rate"], 0.2, 0.8, 0.6),
             f"{row['checksum_fail_rate']:.0%} of sessions failed the SDK integrity checksum.")
    if row["no_heartbeat_rate"] >= 0.3:
        fire("RC_MISSING_HEARTBEAT", _sev(row["no_heartbeat_rate"], 0.3, 0.9, 0.5),
             f"{row['no_heartbeat_rate']:.0%} of long sessions sent no licence heartbeat.")
    if row["foreign_domains"] >= 5:
        fire("RC_KEY_LEAK", _sev(row["foreign_domains"], 5, 15, 0.7),
             f"The licence key was used by people from {row['foreign_domains']} unrelated e-mail domains in "
             f"{row['foreign_countries'] + 1} countries.")
    if row["license_model"] == "trial" and row.get("linked_trials", 0) >= 2:
        fire("RC_TRIAL_RECYCLING", _sev(row["linked_trials"], 2, 6, 0.85),
             f"This trial shares a device or payment card with {row['linked_trials']:.0f} other trial accounts.")
    purpose = str(row.get("purpose", "")).lower()
    tier = str(row.get("tier", "")).lower()
    is_restricted_purpose = tier in ("academic", "evaluation", "student", "non_prod") or \
                            any(p in purpose for p in ("academic", "evaluation", "dev", "non_prod", "student"))
    if is_restricted_purpose:
        corp_share = float(row.get("share_corporate", 0.0))
        sess_rate = float(row.get("sessions_per_seat_day", 0.0))
        active_days = float(row.get("active_days", 0))
        is_drift_flag = bool(row.get("is_compliance_drift", False))
        if is_drift_flag or (corp_share >= 0.35 and active_days >= 15) or sess_rate >= 3.0:
            drift_score = max(corp_share, min(1.0, sess_rate / 3.0)) if not is_drift_flag else 0.85
            declared_name = purpose or tier
            fire("RC_COMPLIANCE_DRIFT", _sev(drift_score, 0.35, 1.0, 0.7),
                 f"License granted strictly for '{declared_name}' use, but telemetry exhibits commercial production "
                 f"scale ({corp_share:.0%} corporate network traffic, {sess_rate:.1f} sessions/seat/day).")
    return fired
