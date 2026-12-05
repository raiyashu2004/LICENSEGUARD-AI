from fastapi.testclient import TestClient

from licenseguard import db
from licenseguard.feedback import simulate_analyst_review
from licenseguard.generator.synthetic import ABUSE_PERSONAS
from licenseguard.pipeline import run_pipeline
from licenseguard.sdk import signed_event


def test_pipeline_catches_abuse_and_spares_lookalikes(demo_db):
    m = demo_db["summary"]["metrics"]
    assert m["recall"] >= 0.9
    assert m["precision"] >= 0.8
    assert m["false_positive_rate_lookalikes"] <= 0.1
    caught = {r["persona"] for r in m["per_persona"] if r["alerted"] > 0}
    assert set(ABUSE_PERSONAS) <= caught


def test_alerts_have_explanations_leakage_and_actions(demo_db):
    alerts = db.read_df("SELECT * FROM alerts", demo_db["engine"])
    assert len(alerts) > 0
    top = alerts.sort_values("priority", ascending=False).iloc[0]
    expl = db.loads(top["explanation_json"])
    assert {"analyst", "sales", "customer", "leakage", "action"} <= set(expl)
    assert expl["analyst"]["reason_codes"]
    assert top["action_code"].startswith("A")
    for word in ("piracy", "fraud", "theft"):
        for msg in alerts["explanation_json"].map(lambda x: db.loads(x)["customer"]["message"].lower()):
            assert word not in msg


def test_feedback_enables_supervised_phase(demo_db):
    res = simulate_analyst_review(top=40, random_quiet=40, engine=demo_db["engine"])
    assert res["confirmed"] >= 5
    summary = run_pipeline(demo_db["engine"], log_mlflow=False)
    assert summary["phase"] == "supervised"
    assert summary["metrics"]["recall"] >= 0.9


def test_api_round_trip(demo_db):
    from licenseguard.api.main import app
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        alerts = c.get("/v1/alerts", params={"limit": 5}).json()["alerts"]
        assert alerts
        aid = alerts[0]["alert_id"]
        assert c.get(f"/v1/alerts/{aid}/explanation", params={"audience": "sales"}).status_code == 200
        ev = signed_event({"event_id": "t-1", "event_type": "session.start", "ts": "2026-01-01T09:00:00Z",
                           "product_id": "cad-pro", "license_id": "lic_0001", "license_model": "named_user",
                           "account_id": "acct_0001", "user_email": "a@b.com",
                           "network": {"ip": "198.51.100.9"}})
        r = c.post("/v1/events:batch", json={"events": [ev]}).json()
        assert r == {"received": 1, "stored": 1, "duplicates": 0, "signature_failures": 0}
        r = c.post("/v1/events:batch", json={"events": [ev]}).json()
        assert r["duplicates"] == 1
        stored = db.read_df("SELECT user_ref, ip24 FROM events WHERE event_id = 't-1'")
        assert stored.iloc[0]["ip24"] == "198.51.100.0/24" and stored.iloc[0]["user_ref"].startswith("u_")
        d = c.post(f"/v1/alerts/{aid}/disposition", json={"label": "confirmed", "reason": "test"}).json()
        assert d["ok"]


def test_live_account_provisioning_and_fast_scoring(demo_db):
    from licenseguard.api.main import app
    with TestClient(app) as c:
        reg = c.post("/v1/accounts", json={
            "account_id": "acct_live_acad", "license_id": "lic_live_acad",
            "name": "Live Academic Drift Test", "industry": "Education",
            "tier": "academic", "seats": 1, "email": "lead@spinout.com",
        }).json()
        assert reg["ok"]
        events = []
        for i in range(4):
            sid = f"live-sess-{i}"
            events.append(signed_event({
                "event_id": f"la-s-{i}", "event_type": "session.start",
                "ts": f"2026-12-01T0{i}:00:00Z", "product_id": "cad-pro",
                "license_id": "lic_live_acad", "license_model": "named_user",
                "account_id": "acct_live_acad", "user_email": f"u{i}@spinout.com",
                "session_id": sid, "device": {"fp_hash": f"FP_LA_{i}"},
                "network": {"ip": "203.0.113.10", "asn": 13335, "asn_type": "corporate",
                            "geo_city": "Pune", "geo_country": "IN", "lat": 18.52, "lon": 73.85},
            }))
            events.append(signed_event({
                "event_id": f"la-e-{i}", "event_type": "session.end",
                "ts": f"2026-12-01T0{i}:45:00Z", "product_id": "cad-pro",
                "license_id": "lic_live_acad", "license_model": "named_user",
                "account_id": "acct_live_acad", "user_email": f"u{i}@spinout.com",
                "session_id": sid, "heartbeat_count": 2,
                "device": {"fp_hash": f"FP_LA_{i}"},
                "network": {"ip": "203.0.113.10", "asn": 13335, "asn_type": "corporate",
                            "geo_city": "Pune", "geo_country": "IN", "lat": 18.52, "lon": 73.85},
            }))
        assert c.post("/v1/events:batch", json={"events": events}).json()["stored"] == 8
        sc = c.post("/v1/accounts/acct_live_acad/score").json()
        assert sc["misuse_class"] == "compliance_drift" and sc["alerted"]

        # Auto-provisioning via /v1/events:batch without calling /v1/accounts first
        auto_ev = signed_event({
            "event_id": "auto-1", "event_type": "session.start", "ts": "2026-12-01T10:00:00Z",
            "product_id": "cad-pro", "license_id": "lic_auto_01", "license_model": "named_user",
            "account_id": "acct_auto_prov", "user_email": "dev@auto.test", "session_id": "s-auto",
            "device": {"fp_hash": "FP_AUTO_1"}, "network": {"ip": "198.51.100.12"},
        })
        assert c.post("/v1/events:batch", json={"events": [auto_ev]}).json()["stored"] == 1
        assert c.post("/v1/accounts/acct_auto_prov/score").status_code == 200
