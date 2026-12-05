"""Send a few signed telemetry events to a running API, the way the client SDK would.

    uvicorn licenseguard.api.main:app --port 8000      # in one terminal
    python scripts/send_sample_events.py               # in another
"""
from __future__ import annotations

import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from licenseguard.sdk import signed_event  # noqa: E402

API = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"


def main() -> None:
    now = datetime.now(timezone.utc)
    session = f"s-{uuid.uuid4().hex[:8]}"
    base = {"product_id": "cad-pro", "license_id": "lic_0001", "license_model": "named_user",
            "account_id": "acct_0001", "user_email": "demo.user@example.com",
            "device": {"hardware_id": "DEMO-LAPTOP-01", "os": "Windows 11 23H2"},
            "network": {"ip": "203.0.113.42", "asn": 24560, "asn_type": "isp", "geo_city": "Pune",
                        "geo_country": "IN", "lat": 18.52, "lon": 73.86},
            "session_id": session}
    events = [
        {**base, "event_id": str(uuid.uuid4()), "event_type": "session.start", "ts": now.isoformat(),
         "integrity": {"seq": 1}},
        {**base, "event_id": str(uuid.uuid4()), "event_type": "feature.use",
         "ts": (now + timedelta(minutes=5)).isoformat(), "feature": {"code": "core.modeling", "qty": 0.5},
         "integrity": {"seq": 2}},
        {**base, "event_id": str(uuid.uuid4()), "event_type": "session.end",
         "ts": (now + timedelta(minutes=60)).isoformat(), "heartbeat_count": 6, "integrity": {"seq": 3}},
    ]
    payload = {"events": [signed_event(e) for e in events]}
    r = httpx.post(f"{API}/v1/events:batch", json=payload, timeout=30)
    print(r.status_code, r.json())


if __name__ == "__main__":
    main()
