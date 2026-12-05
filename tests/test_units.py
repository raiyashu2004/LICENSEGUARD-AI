from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from licenseguard.actions.recommender import recommend
from licenseguard.detection.rules import evaluate_rules
from licenseguard.features.identity import credential_stats, js_distance
from licenseguard.privacy import (domain_ref_from_email, pseudonym, sign_event, truncate_ip, user_ref_from_email,
                                  verify_event)
from licenseguard.scoring.fusion import fuse, misuse_class, severity
from licenseguard.scoring.leakage import leakage

FEATS = ["a", "b", "c", "d", "e"]
T0 = datetime(2026, 1, 5)


# ---------------------------------------------------------------- privacy
def test_pseudonyms_are_stable_and_hide_raw_values():
    ref = user_ref_from_email("Priya.Sharma@Acme.com")
    assert ref == user_ref_from_email("priya.sharma@acme.com")
    assert "priya" not in ref and ref.startswith("u_")
    assert domain_ref_from_email("x@acme.com") == domain_ref_from_email("y@ACME.com")
    assert pseudonym("abc", salt="s1") != pseudonym("abc", salt="s2")


def test_ip_truncation():
    assert truncate_ip("203.0.113.77") == "203.0.113.0/24"
    assert truncate_ip("2001:db8:abcd:12::1") == "2001:db8:abcd::/48"


def test_signature_round_trip_and_tamper_detection():
    ev = {"event_id": "e1", "ts": "2026-01-01T00:00:00Z", "integrity": {"seq": 3}}
    ev["integrity"]["sig"] = sign_event(ev)
    assert verify_event(ev)
    ev["integrity"]["seq"] = 4
    assert not verify_event(ev)


# ---------------------------------------------------------------- identity
def _sessions(rows):
    """rows: (device, start_hour_offset, minutes, lat, lon, city)"""
    out = []
    for i, (dev, h, m, lat, lon, city) in enumerate(rows):
        start = T0 + timedelta(hours=h)
        out.append({"session_id": f"s{i}", "user_ref": "u1", "device_key": dev, "start": start,
                    "end": start + timedelta(minutes=m), "minutes": m, "lat": lat, "lon": lon, "city": city,
                    "is_vpn": False, "is_hosting": False, "is_machine": False,
                    "date": (start + timedelta(hours=5)).replace(hour=0, minute=0)})
    return pd.DataFrame(out)


def _feature_use(sessions, profiles, n=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in sessions.itertuples():
        p = profiles[s.device_key]
        for f in rng.choice(FEATS, size=3, p=p):
            rows.append({"session_id": s.session_id, "user_ref": "u1", "feature_code": f,
                         "device_key": s.device_key})
    return pd.DataFrame(rows)


def test_one_person_two_devices_counts_as_one():
    rows = []
    for d in range(20):
        rows.append(("laptop", 24 * d + 4, 180, 18.5, 73.9, "Pune"))
        rows.append(("desktop", 24 * d + 8, 150, 18.5, 73.9, "Pune"))
    s = _sessions(rows)
    prof = {"laptop": [0.4, 0.3, 0.2, 0.05, 0.05], "desktop": [0.4, 0.3, 0.2, 0.05, 0.05]}
    stats = credential_stats(s, _feature_use(s, prof), FEATS, T0 + timedelta(days=10))
    assert stats.est_mid == 1
    assert stats.max_concurrency == 1


def test_turn_taking_crew_is_several_people_without_overlap():
    profiles = {"d1": [0.85, 0.05, 0.04, 0.03, 0.03], "d2": [0.03, 0.85, 0.05, 0.04, 0.03],
                "d3": [0.03, 0.04, 0.85, 0.05, 0.03], "d4": [0.03, 0.03, 0.04, 0.05, 0.85]}
    rows = []
    for d in range(20):
        for k, dev in enumerate(profiles):
            rows.append((dev, 24 * d + 1 + 4 * k, 236, 18.5, 73.9, "Pune"))  # 4-minute hand-offs
    s = _sessions(rows)
    stats = credential_stats(s, _feature_use(s, profiles), FEATS, T0 + timedelta(days=10))
    assert stats.max_concurrency == 1
    assert stats.est_low >= 3
    assert stats.handoffs >= 50


def test_simultaneous_use_in_two_cities_is_impossible_travel():
    rows = []
    for d in range(10):
        rows.append(("a", 24 * d + 4, 240, 18.5, 73.9, "Pune"))
        rows.append(("b", 24 * d + 5, 240, 12.97, 77.6, "Bengaluru"))
    s = _sessions(rows)
    prof = {"a": [0.2] * 5, "b": [0.2] * 5}
    stats = credential_stats(s, _feature_use(s, prof), FEATS, T0 + timedelta(days=5))
    assert stats.est_mid == 2
    assert stats.impossible_travel >= 10


def test_js_distance_bounds():
    p = np.array([0.5, 0.5, 0.0])
    q = np.array([0.0, 0.0, 1.0])
    assert js_distance(p, p) == 0.0
    assert abs(js_distance(p, q) - 1.0) < 1e-9


# ---------------------------------------------------------------- rules / fusion
def base_row(**kw):
    row = dict(license_model="named_user", seats=3, tier="standard", est_humans_low=3, est_humans_mid=3,
               est_humans_high=3, devices_per_cred_max=1, handoffs_per_30d=0, impossible_travel=0,
               cities_7d_max=1, span_p90_max=8, peak_concurrency=0, clone_family_max=0, active_nodes=0,
               activations_per_day_max=0, fp_shared_accounts=0, unentitled_calls=0, unentitled_share=0,
               unentitled_features=[], checksum_fail_rate=0, no_heartbeat_rate=0, foreign_domains=0,
               foreign_countries=0, linked_trials=0)
    row.update(kw)
    return pd.Series(row)


def test_normal_account_fires_no_rule():
    assert evaluate_rules(base_row()) == {}


def test_seat_rule_and_class():
    rules = evaluate_rules(base_row(est_humans_low=7, est_humans_mid=8, est_humans_high=9))
    assert "RC_HUMANS_OVER_SEATS" in rules
    assert misuse_class(rules) == "sharing"


def test_sharing_rules_do_not_apply_to_node_locked():
    rules = evaluate_rules(base_row(license_model="node_locked", handoffs_per_30d=80, est_humans_low=10))
    assert "RC_STAGGERED_HANDOFF" not in rules and "RC_HUMANS_OVER_SEATS" not in rules


def test_unlocker_is_feature_overuse_and_key_leak_is_piracy():
    r1 = evaluate_rules(base_row(unentitled_calls=200, unentitled_share=0.5, unentitled_features=["x"],
                                 checksum_fail_rate=0.8))
    assert misuse_class(r1) == "feature_overuse"
    r2 = evaluate_rules(base_row(foreign_domains=18, foreign_countries=3))
    assert misuse_class(r2) == "piracy"


def test_benign_context_discounts_soft_but_not_hard_evidence():
    soft = {"R": {"severity": 1.0, "hard": False, "misuse_class": "sharing", "code": "R"}}
    hard = {"H": {"severity": 1.0, "hard": True, "misuse_class": "piracy", "code": "H"}}
    assert fuse(soft, 0, 0, 0, benign=1.0)["p_fused"] < fuse(soft, 0, 0, 0, benign=0.0)["p_fused"]
    assert fuse(hard, 0, 0, 0, benign=1.0)["p_fused"] == fuse(hard, 0, 0, 0, benign=0.0)["p_fused"]


def test_severity_needs_confidence_for_critical():
    assert severity(0.9, 0.9) == "critical"
    assert severity(0.9, 0.5) == "high"
    assert severity(0.2, 1.0) == "low"


# ---------------------------------------------------------------- leakage / actions
def test_sharing_leakage_formula():
    as_of = datetime(2026, 1, 1)
    row = base_row(product_id="cad-pro", seats=5, est_humans_low=9, est_humans_mid=11, est_humans_high=13,
                   renewal_date=as_of + timedelta(days=240))
    lk = leakage(row, "sharing", 0.9, as_of)
    assert lk["months_remaining"] == 8.0
    assert lk["p50"] == (11 - 5) * 100 * 8
    assert lk["p10"] < lk["p50"] < lk["p90"]
    assert lk["expected"] == round(0.9 * lk["p50"], 2)


def test_guardrail_blocks_enforcement_for_large_or_renewing_accounts():
    big = recommend("feature_overuse", None, 0.95, 50000, arr=250000, days_to_renewal=300)
    assert big["action_code"] != "A5" and "A5" not in big["ev_table"]
    soon = recommend("abnormal_activation", None, 0.95, 20000, arr=5000, days_to_renewal=30)
    assert "A5" not in soon["ev_table"]
    ok = recommend("abnormal_activation", None, 0.99, 20000, arr=3000, days_to_renewal=300)
    assert ok["action_code"] == "A5" and ok["requires_approval"]


def test_low_probability_means_monitor():
    rec = recommend("sharing", "business", 0.05, 500, arr=20000, days_to_renewal=200)
    assert rec["action_code"] == "A0"


def test_compliance_drift_rule_and_class():
    row = base_row(tier="academic", purpose="academic", share_corporate=0.8, active_days=30, sessions_per_seat_day=3.5)
    rules = evaluate_rules(row)
    assert "RC_COMPLIANCE_DRIFT" in rules
    assert misuse_class(rules) == "compliance_drift"


def test_compliance_drift_leakage():
    as_of = datetime(2026, 1, 1)
    row = base_row(product_id="cad-pro", seats=10, tier="academic", renewal_date=as_of + timedelta(days=180))
    lk = leakage(row, "compliance_drift", 0.9, as_of)
    assert lk["months_remaining"] == 6.0
    # CAD pro is 100/mo, academic discount leaves 85/mo gap per seat
    assert lk["p50"] == round(10 * (100.0 * 0.85) * 6.0, 2)
    assert lk["expected"] == round(0.9 * lk["p50"], 2)


def test_client_tier_adaptation_defense_critical():
    # Defense client should NEVER get technical lockout (A5) or in-product nudge (A1)
    rec = recommend("compliance_drift", None, 0.95, 30000, arr=40000, days_to_renewal=250,
                    industry="Defense / Aerospace")
    assert rec["client_tier"] == "defense_critical"
    assert "A5" not in rec["ev_table"]
    assert "A1" not in rec["ev_table"]
    assert "Defense" in rec["owner"] or "Liaison" in rec["owner"] or "Compliance" in rec["owner"]

