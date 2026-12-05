"""LicenseGuard AI - Dummy Telemetry Application.

Fulfills Thales MoM Action Items 4 & 5:
Generates real telemetry from physical devices across team members (GLA University
team: Achintya Rai, Ayushman Shukla, Mohd. Almas, Sanskar Tripathi, Akshat Tripathi)
and transmits signed HMAC-SHA256 events to the LicenseGuard ingestion gateway.

Usage:
    python scripts/dummy_app.py
    python scripts/dummy_app.py --mode 1 --member 1 --duration 2 --trigger-run
    python scripts/dummy_app.py --mode 2 --trigger-run
    python scripts/dummy_app.py --mode 3 --trigger-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from licenseguard.sdk import signed_event  # noqa: E402

DEFAULT_API = os.getenv("LICENSEGUARD_API", "http://localhost:8000")

TEAM_MEMBERS = {
    "1": ("Achintya Rai", "achintya@gla.ac.in", "GLA University - Mathura"),
    "2": ("Ayushman Shukla", "ayushman@gla.ac.in", "GLA University - Mathura"),
    "3": ("Mohd. Almas", "almas@gla.ac.in", "GLA University - Mathura"),
    "4": ("Sanskar Tripathi", "sanskar@gla.ac.in", "GLA University - Mathura"),
    "5": ("Akshat Tripathi", "akshat@gla.ac.in", "GLA University - Mathura"),
}


def _machine_uuid() -> str:
    """Return a deterministic machine identifier on macOS/Linux/Windows."""
    if platform.system() == "Darwin":
        try:
            import subprocess
            out = subprocess.check_output(
                ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
                text=True, timeout=2, stderr=subprocess.DEVNULL,
            )
            for line in out.splitlines():
                if "IOPlatformUUID" in line:
                    return line.split('"')[-2]
        except Exception:
            pass
    return f"{socket.gethostname()}-{platform.machine()}-{uuid.getnode()}"


def get_hardware_info(salt: str = "") -> dict:
    """Capture genuine hardware and operating system parameters."""
    host = socket.gethostname()
    os_name = f"{platform.system()} {platform.release()}"
    machine_id = _machine_uuid()
    raw_hw = f"{host}-{machine_id}-{platform.machine()}{('-' + salt) if salt else ''}"
    hw_id = hashlib.sha256(raw_hw.encode()).hexdigest()[:16].upper()
    comp_hash = hashlib.sha256(f"{platform.processor()}-{machine_id}{('-' + salt) if salt else ''}".encode()).hexdigest()[:16]

    return {
        "hardware_id": f"DEV-{hw_id}",
        "fp_hash": hw_id,
        "fp_components_hash": comp_hash,
        "os": os_name,
        "hostname": host,
        "is_vm": "virtual" in host.lower() or "hyperv" in host.lower(),
    }


def get_public_network_info() -> dict:
    """Attempt to detect public IP and geo location; fallback to safe defaults."""
    try:
        req = urllib.request.Request(
            "https://ipapi.co/json/",
            headers={"User-Agent": "LicenseGuard-DummyApp/1.0"},
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode())
            raw_asn = str(data.get("asn") or "55836").replace("AS", "")
            asn = int(raw_asn) if raw_asn.isdigit() else 55836
            return {
                "ip": data.get("ip") or "103.25.230.12",
                "asn": asn,
                "asn_type": "isp",
                "geo_city": data.get("city") or "Mathura",
                "geo_country": data.get("country_code") or "IN",
                "lat": float(data.get("latitude") or 27.49),
                "lon": float(data.get("longitude") or 77.67),
            }
    except Exception:
        return {
            "ip": "103.25.230.12",
            "asn": 55836,
            "asn_type": "isp",
            "geo_city": "Mathura",
            "geo_country": "IN",
            "lat": 27.49,
            "lon": 77.67,
        }


def _http_json(url: str, payload: dict | None = None, method: str | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        return {"error": f"HTTP {exc.code}: {body}"}
    except Exception as exc:
        return {"error": str(exc)}


def register_account(api_url: str, account_id: str, license_id: str, name: str, email: str,
                     industry: str = "Technology", tier: str = "standard", seats: int = 1,
                     city: str = "Mathura", country: str = "IN",
                     size_band: str = "1-5", arr: float | None = None,
                     renewal_days: int = 180) -> dict:
    """Register or update account and license metadata so detection scores this client."""
    payload = {
        "account_id": account_id,
        "license_id": license_id,
        "name": name,
        "email": email,
        "industry": industry,
        "size_band": size_band,
        "tier": tier,
        "seats": seats,
        "city": city,
        "country": country,
        "renewal_days": renewal_days,
    }
    if arr is not None:
        payload["arr"] = arr
    return _http_json(f"{api_url.rstrip('/')}/v1/accounts", payload)


def declare_environment(api_url: str, account_id: str, env_type: str, note: str = "") -> dict:
    return _http_json(f"{api_url.rstrip('/')}/v1/accounts/{account_id}/environments",
                      {"env_type": env_type, "note": note})


def post_events(api_url: str, events: list[dict]) -> dict:
    """Transmit HMAC-signed events to the LicenseGuard ingestion gateway."""
    endpoint = f"{api_url.rstrip('/')}/v1/events:batch"
    signed_payload = {"events": [signed_event(e) for e in events]}
    return _http_json(endpoint, signed_payload)


def post_events_chunked(api_url: str, events: list[dict], chunk_size: int = 1000) -> dict:
    """Transmit large batches in chunks so every event is signed and ingested cleanly."""
    totals = {"received": 0, "stored": 0, "duplicates": 0, "signature_failures": 0}
    for i in range(0, len(events), chunk_size):
        res = post_events(api_url, events[i:i + chunk_size])
        if "error" in res:
            return res
        for k in totals:
            totals[k] += int(res.get(k, 0))
    return totals


def trigger_detection(api_url: str, wait: bool = True) -> dict:
    """Trigger the detection pipeline via API and optionally wait until done."""
    base = api_url.rstrip("/")
    res = _http_json(f"{base}/v1/pipeline/run", payload={}, method="POST")
    print(f"  [>] Pipeline trigger: {res}")
    if not wait or "error" in res:
        return res
    while True:
        time.sleep(2)
        st = _http_json(f"{base}/v1/pipeline/status")
        if st.get("status") in ("done", "failed") or "error" in st:
            print(f"  [>] Pipeline finished: {st}")
            return st


class TelemetrySession:
    def __init__(self, api_url: str, account_id: str, license_id: str, email: str,
                 product_id: str = "cad-pro", license_model: str = "named_user",
                 tier: str = "standard", corporate_net: bool = False,
                 hw: dict | None = None, net: dict | None = None):
        self.api_url = api_url
        self.account_id = account_id
        self.license_id = license_id
        self.email = email
        self.product_id = product_id
        self.license_model = license_model
        self.tier = tier
        self.session_id = f"sess-{uuid.uuid4().hex[:8]}"
        self.hw = dict(hw or get_hardware_info())
        self.net = dict(net or get_public_network_info())
        if corporate_net:
            self.net["asn_type"] = "corporate"
            self.net["asn"] = 13335
        self.seq = 1
        self.active = False

    def _base_event(self) -> dict:
        return {
            "product_id": self.product_id,
            "license_id": self.license_id,
            "license_model": self.license_model,
            "account_id": self.account_id,
            "user_email": self.email,
            "session_id": self.session_id,
            "device": {
                "hardware_id": self.hw["hardware_id"],
                "fp_hash": self.hw["fp_hash"],
                "fp_components_hash": self.hw["fp_components_hash"],
                "os": self.hw["os"],
                "is_vm": self.hw["is_vm"],
            },
            "network": self.net,
            "integrity": {
                "seq": self.seq,
                "sdk_checksum_ok": True,
                "debugger_detected": False,
            },
        }

    def _build_event(self, event_type: str, ts: datetime | None = None, **extra) -> dict:
        ev = {
            **self._base_event(),
            "event_id": str(uuid.uuid4()),
            "event_type": event_type,
            "ts": (ts or datetime.now(timezone.utc)).isoformat(),
            **extra,
        }
        self.seq += 1
        return ev

    def start(self, ts: datetime | None = None) -> dict:
        ev = self._build_event("session.start", ts=ts)
        self.active = True
        res = post_events(self.api_url, [ev])
        print(f"  [+] Session STARTED: {self.session_id} on {self.hw['hostname']} ({self.hw['os']}) "
              f"[{self.net.get('geo_city')}]")
        print(f"      Ingest Response: {res}")
        return res

    def heartbeat(self, count: int = 1, ts: datetime | None = None) -> dict:
        return post_events(self.api_url, [self._build_event("session.heartbeat", ts=ts, heartbeat_count=count)])

    def feature_use(self, code: str = "core.modeling", qty: float = 1.0, ts: datetime | None = None) -> dict:
        res = post_events(self.api_url, [self._build_event("feature.use", ts=ts, feature={"code": code, "qty": qty})])
        print(f"  [+] Feature Used: '{code}' (qty={qty}) -> {res}")
        return res

    def end(self, total_heartbeats: int = 5, ts: datetime | None = None) -> dict:
        self.active = False
        res = post_events(self.api_url, [self._build_event("session.end", ts=ts, heartbeat_count=total_heartbeats)])
        print(f"  [+] Session ENDED: {self.session_id}")
        return res


def run_normal_session(api_url: str, member_key: str = "1", duration: int | None = None) -> None:
    """Run a genuine single-device session from the current local system."""
    name, email, campus = TEAM_MEMBERS.get(member_key, TEAM_MEMBERS["1"])
    slug = email.split("@")[0]
    account_id, license_id = f"acct_{slug}", f"lic_{slug}"
    net = get_public_network_info()
    reg = register_account(
        api_url, account_id, license_id, f"{name} ({campus})", email,
        industry="Education", tier="standard", seats=1,
        city=net["geo_city"], country=net["geo_country"],
    )
    print(f"\nAccount registered: {reg}")
    sess = TelemetrySession(api_url, account_id, license_id, email, net=net)
    sess.start()
    sess.feature_use("core.modeling", 1.0)
    if duration is None:
        print("Session running. Press Enter to end session...")
        input()
    else:
        time.sleep(max(1, duration))
        sess.heartbeat(1)
        sess.feature_use("core.drafting", 1.0)
    sess.end(2)


def demo_credential_sharing(api_url: str) -> None:
    """Simulate multiple people & cities sharing ONE named-user seat, anchored to this device."""
    print("\n" + "=" * 70)
    print("DEMO SCENARIO: Credential Sharing (Primary Thales Interest)")
    print("=" * 70)
    print("Emulating 4 distinct people/devices across cities sharing 1 named-user seat")
    print("Credential: shared.engineer@acme-corp.com | License: lic_thales_01\n")

    shared_email = "shared.engineer@acme-corp.com"
    account_id = "acct_thales_demo"
    lic_id = "lic_thales_01"
    local_hw = get_hardware_info(salt="sharing-demo")
    local_net = get_public_network_info()

    reg = register_account(
        api_url, account_id, lic_id, "Acme Corp (Shared Seat Demo)", shared_email,
        industry="Manufacturing", tier="standard", seats=1,
        city=local_net["geo_city"], country=local_net["geo_country"],
    )
    print(f"Account registered: {reg}")

    devices = [
        ("Local Mac", local_hw, local_net, ["core.modeling"]),
        ("Pune Workstation",
         {"hardware_id": "DEV-PUNE-WS-02", "fp_hash": "HASHPUNE0002",
          "fp_components_hash": "COMPPUNE0002", "os": "Windows 11 Pro",
          "hostname": "pune-cad-02", "is_vm": False},
         {"ip": "182.72.10.45", "asn": 9498, "asn_type": "isp",
          "geo_city": "Pune", "geo_country": "IN", "lat": 18.52, "lon": 73.85},
         ["core.drafting"]),
        ("Bengaluru Laptop",
         {"hardware_id": "DEV-BLR-LAP-03", "fp_hash": "HASHBLR00003",
          "fp_components_hash": "COMPBLR00003", "os": "Ubuntu 24.04",
          "hostname": "blr-sim-03", "is_vm": False},
         {"ip": "49.205.88.14", "asn": 24560, "asn_type": "isp",
          "geo_city": "Bengaluru", "geo_country": "IN", "lat": 12.97, "lon": 77.59},
         ["sim.basic"]),
        ("Mumbai Desktop",
         {"hardware_id": "DEV-BOM-DT-04", "fp_hash": "HASHBOM00004",
          "fp_components_hash": "COMPBOM00004", "os": "Windows 11 Enterprise",
          "hostname": "bom-eng-04", "is_vm": False},
         {"ip": "115.96.42.77", "asn": 55836, "asn_type": "isp",
          "geo_city": "Mumbai", "geo_country": "IN", "lat": 19.07, "lon": 72.87},
         ["render.basic", "core.assembly"]),
    ]

    now = datetime.now(timezone.utc)
    batch: list[dict] = []
    # Build 3 days of overlapping & impossible-travel sessions across the 4 devices
    for day_offset in (3, 2, 1):
        day_start = now - timedelta(days=day_offset)
        for idx, (_label, hw, net, feats) in enumerate(devices):
            t0 = day_start + timedelta(minutes=30 * idx)
            t1 = t0 + timedelta(minutes=90)
            s = TelemetrySession(api_url, account_id, lic_id, shared_email, hw=hw, net=net)
            batch.append(s._build_event("session.start", ts=t0))
            for f_i, feat in enumerate(feats):
                batch.append(s._build_event("feature.use", ts=t0 + timedelta(minutes=15 * (f_i + 1)),
                                            feature={"code": feat, "qty": 3.0}))
            batch.append(s._build_event("session.heartbeat", ts=t0 + timedelta(minutes=45), heartbeat_count=2))
            batch.append(s._build_event("session.end", ts=t1, heartbeat_count=3))

    res = post_events(api_url, batch)
    print(f"  [+] Historical multi-device sharing batch posted ({len(batch)} events): {res}")

    # Plus a live real-time session pair right now from the local system
    print("\n--- [Device 1: Current Local System] Live session ---")
    live1 = TelemetrySession(api_url, account_id, lic_id, shared_email, hw=local_hw, net=local_net)
    live1.start()
    live1.feature_use("core.modeling", 1.5)
    time.sleep(1)
    live1.heartbeat(1)

    print("\n--- [Device 2: Pune Branch] Concurrent live session with SAME login ---")
    live2 = TelemetrySession(api_url, account_id, lic_id, shared_email,
                             hw=devices[1][1], net=devices[1][2])
    live2.start()
    live2.feature_use("core.drafting", 2.0)
    time.sleep(1)
    live1.end(2)
    live2.end(2)

    print("\n[OK] Credential sharing events ingested! Run detection or check Dashboard / API /v1/alerts.")


def demo_compliance_drift(api_url: str) -> None:
    """Simulate compliance drift: Academic license used on corporate networks for commercial workloads."""
    print("\n" + "=" * 70)
    print("DEMO SCENARIO: Compliance Drift (New Thales Requirement)")
    print("=" * 70)
    print("License Purpose: ACADEMIC / STUDENT (Discounted 85%)")
    print("Actual Usage: Commercial corporate production pipeline at scale\n")

    email = "research.lead@glau-commercial-spinout.com"
    account_id = "acct_academic_drift"
    lic_id = "lic_acad_01"
    local_hw = get_hardware_info(salt="academic-drift")
    local_net = get_public_network_info()

    reg = register_account(
        api_url, account_id, lic_id, "GLAU Commercial Spinout (Academic)", email,
        industry="Education", tier="academic", seats=1,
        city=local_net["geo_city"], country=local_net["geo_country"],
    )
    print(f"Account registered: {reg}")

    now = datetime.now(timezone.utc)
    batch: list[dict] = []
    for i in range(4):
        t0 = now - timedelta(hours=6 - i)
        s = TelemetrySession(api_url, account_id, lic_id, email,
                             tier="academic", corporate_net=True, hw=local_hw, net=local_net)
        batch.append(s._build_event("session.start", ts=t0))
        for j, feat in enumerate(["core.modeling", "sim.basic", "sim.cfd_solver"]):
            batch.append(s._build_event("feature.use", ts=t0 + timedelta(minutes=10 * (j + 1)),
                                        feature={"code": feat, "qty": 4.0}))
        batch.append(s._build_event("session.heartbeat", ts=t0 + timedelta(minutes=30), heartbeat_count=2))
        batch.append(s._build_event("session.end", ts=t0 + timedelta(minutes=45), heartbeat_count=3))

    res = post_events(api_url, batch)
    print(f"  [+] Corporate-network academic workload batch posted ({len(batch)} events): {res}")

    # Live session right now from the user's machine
    live = TelemetrySession(api_url, account_id, lic_id, email,
                            tier="academic", corporate_net=True, hw=local_hw, net=local_net)
    live.start()
    live.feature_use("sim.cfd_solver", 4.0)
    live.heartbeat(2)
    live.end(2)

    print("\n[OK] Compliance drift telemetry transmitted with corporate ASN markers.")


def _emit_session(events: list[dict], api_url: str, account_id: str, license_id: str, email: str,
                  hw: dict, net: dict, start_ts: datetime, minutes: int,
                  features: list[tuple[str, float]], tier: str = "standard") -> None:
    s = TelemetrySession(api_url, account_id, license_id, email, tier=tier, hw=hw, net=net)
    events.append(s._build_event("session.start", ts=start_ts))
    step = max(2, minutes // max(1, len(features) + 1))
    for i, (code, qty) in enumerate(features):
        events.append(s._build_event("feature.use", ts=start_ts + timedelta(minutes=step * (i + 1)),
                                     feature={"code": code, "qty": qty}))
    hb = max(1, minutes // 20)
    events.append(s._build_event("session.heartbeat", ts=start_ts + timedelta(minutes=max(1, minutes // 2)),
                                 heartbeat_count=hb))
    events.append(s._build_event("session.end", ts=start_ts + timedelta(minutes=minutes),
                                 heartbeat_count=hb))


def _make_hw(tag: str, os_name: str = "Windows 11 Pro") -> dict:
    h = hashlib.sha256(tag.encode()).hexdigest()[:16].upper()
    c = hashlib.sha256(f"comp-{tag}".encode()).hexdigest()[:16]
    return {"hardware_id": f"DEV-{h}", "fp_hash": h, "fp_components_hash": c,
            "os": os_name, "hostname": tag, "is_vm": False}


def demo_concrete_proof(api_url: str) -> None:
    """Generate a substantial multi-week, multi-account signed telemetry proof dataset."""
    print("\n" + "=" * 70)
    print("CONCRETE PROOF GENERATOR: Multi-Week Team + Thales Demo Telemetry")
    print("=" * 70)

    local_hw = get_hardware_info()
    local_net = get_public_network_info()
    now = datetime.now(timezone.utc)
    all_events: list[dict] = []

    cities = {
        "Agra": local_net,
        "Mathura": {"ip": "103.25.230.12", "asn": 55836, "asn_type": "isp",
                    "geo_city": "Mathura", "geo_country": "IN", "lat": 27.49, "lon": 77.67},
        "Delhi": {"ip": "122.161.48.20", "asn": 24560, "asn_type": "isp",
                  "geo_city": "Delhi", "geo_country": "IN", "lat": 28.61, "lon": 77.20},
        "Jaipur": {"ip": "117.211.90.15", "asn": 9829, "asn_type": "isp",
                   "geo_city": "Jaipur", "geo_country": "IN", "lat": 26.91, "lon": 75.78},
        "Pune": {"ip": "182.72.10.45", "asn": 9498, "asn_type": "isp",
                 "geo_city": "Pune", "geo_country": "IN", "lat": 18.52, "lon": 73.85},
        "Bengaluru": {"ip": "49.205.88.14", "asn": 24560, "asn_type": "isp",
                      "geo_city": "Bengaluru", "geo_country": "IN", "lat": 12.97, "lon": 77.59},
        "Mumbai": {"ip": "115.96.42.77", "asn": 55836, "asn_type": "isp",
                   "geo_city": "Mumbai", "geo_country": "IN", "lat": 19.07, "lon": 72.87},
        "Hyderabad": {"ip": "183.82.114.22", "asn": 9498, "asn_type": "isp",
                      "geo_city": "Hyderabad", "geo_country": "IN", "lat": 17.38, "lon": 78.48},
        "VPN-SG": {"ip": "185.156.73.10", "asn": 212238, "asn_type": "vpn",
                   "geo_city": "Singapore", "geo_country": "SG", "lat": 1.35, "lon": 103.82},
        "VPN-DE": {"ip": "194.36.25.44", "asn": 212238, "asn_type": "vpn",
                   "geo_city": "Frankfurt", "geo_country": "DE", "lat": 50.11, "lon": 8.68},
    }

    # 1. Five benign GLA team members (multi-device, VPN, traveller, normal) -> 0 false positives
    team_specs = [
        ("1", "acct_achintya", "lic_achintya", "Achintya Rai (GLA University - Mathura)", True, "normal"),
        ("2", "acct_ayushman", "lic_ayushman", "Ayushman Shukla (GLA University - Mathura)", False, "normal"),
        ("3", "acct_almas", "lic_almas", "Mohd. Almas (GLA University - Mathura)", False, "vpn"),
        ("4", "acct_sanskar", "lic_sanskar", "Sanskar Tripathi (GLA University - Mathura)", False, "travel"),
        ("5", "acct_akshat", "lic_akshat", "Akshat Tripathi (GLA University - Mathura)", False, "normal"),
    ]
    for key, aid, lid, full_name, use_local_mac, mode in team_specs:
        _name, email, _campus = TEAM_MEMBERS[key]
        register_account(api_url, aid, lid, full_name, email, industry="Education",
                         tier="standard", seats=1, city=local_net["geo_city"],
                         country=local_net["geo_country"], renewal_days=240)
        if mode == "vpn":
            declare_environment(api_url, aid, "vpn", "Team member uses university/research VPN")
        elif mode == "travel":
            declare_environment(api_url, aid, "travel", "Authorized field travel across Mathura / Delhi / Jaipur")
        hw1 = local_hw if use_local_mac else _make_hw(f"{aid}-laptop", "macOS 15")
        hw2 = _make_hw(f"{aid}-lab-desktop", "Windows 11 Pro")
        for d in range(18, 0, -1):
            base = (now - timedelta(days=d)).replace(hour=4, minute=0, second=0, microsecond=0)
            net = cities["VPN-SG" if (mode == "vpn" and d % 2 == 0) else
                         ("VPN-DE" if (mode == "vpn" and d % 3 == 0) else
                          (["Mathura", "Delhi", "Jaipur"][d % 3] if mode == "travel" else "Mathura"))]
            if use_local_mac and d % 3 != 0:
                net = local_net
            _emit_session(all_events, api_url, aid, lid, email, hw1, net, base, 120,
                          [("core.modeling", 2.0), ("core.drafting", 1.5), ("sim.basic", 0.5)])
            if use_local_mac and d % 2 == 0:
                # Same person, second device (lab PC), non-overlapping afternoon session, same feature mix
                _emit_session(all_events, api_url, aid, lid, email, hw2, cities["Mathura"],
                              base + timedelta(hours=5), 90,
                              [("core.modeling", 1.5), ("core.drafting", 1.0), ("sim.basic", 0.5)])

    # 2. Credential Sharing A: Concurrent multi-city sharing (1 seat, 4 people, local Mac anchored)
    register_account(api_url, "acct_thales_demo", "lic_thales_01",
                     "Acme Corp (Concurrent Credential Sharing)", "shared.engineer@acme-corp.com",
                     industry="Manufacturing", size_band="6-20", tier="standard", seats=1,
                     city=local_net["geo_city"], country=local_net["geo_country"], renewal_days=240)
    sh_devs = [
        (get_hardware_info(salt="sharing-demo"), local_net, [("core.modeling", 4.0), ("core.assembly", 1.5)]),
        (_make_hw("acme-pune-02"), cities["Pune"], [("core.drafting", 4.5), ("render.basic", 1.0)]),
        (_make_hw("acme-blr-03", "Ubuntu 24.04"), cities["Bengaluru"], [("sim.basic", 5.0)]),
        (_make_hw("acme-bom-04"), cities["Mumbai"], [("render.basic", 3.5), ("core.drafting", 1.5)]),
    ]
    for d in range(14, 0, -1):
        base = (now - timedelta(days=d)).replace(hour=3, minute=0, second=0, microsecond=0)
        for idx, (hw, net, feats) in enumerate(sh_devs):
            _emit_session(all_events, api_url, "acct_thales_demo", "lic_thales_01",
                          "shared.engineer@acme-corp.com", hw, net,
                          base + timedelta(minutes=30 * idx, hours=idx), 150, feats)

    # 3. Credential Sharing B: Zero-overlap turn-taking handoffs (2 seats, 5 people)
    register_account(api_url, "acct_turn_sharing", "lic_turn_01",
                     "Bharat Precision Engineering (Turn-Taking Sharing)", "cad.pool@bharatprecision.in",
                     industry="Automotive", size_band="1-5", tier="standard", seats=2,
                     city="Pune", country="IN", renewal_days=270)
    turn_specs = [
        ("bharat-d1", [("core.modeling", 5.0)]),
        ("bharat-d2", [("core.drafting", 5.0)]),
        ("bharat-d3", [("sim.basic", 5.0)]),
        ("bharat-d4", [("render.basic", 5.0)]),
        ("bharat-d5", [("core.assembly", 5.0)]),
    ]
    for d in range(16, 0, -1):
        t_cur = (now - timedelta(days=d)).replace(hour=2, minute=0, second=0, microsecond=0)
        for tag, feats in turn_specs:
            _emit_session(all_events, api_url, "acct_turn_sharing", "lic_turn_01",
                          "cad.pool@bharatprecision.in", _make_hw(tag), cities["Pune"],
                          t_cur, 117, feats)
            t_cur += timedelta(minutes=120)   # 3-minute staggered handoff, zero overlap

    # 4. Credential Sharing C: Defense & Critical Infrastructure (Client-Tier Guardrail proof)
    register_account(api_url, "acct_defense_sharing", "lic_def_01",
                     "Hindustan Aeronautics & Defense Systems", "avionics.eng@hal-defense.in",
                     industry="Defense / Aerospace", size_band="21+", arr=120000.0,
                     tier="standard", seats=3, city="Bengaluru", country="IN", renewal_days=250)
    def_creds = [
        ("avionics.lead@hal-defense.in", [
            (_make_hw("hal-blr-1"), cities["Bengaluru"], [("core.modeling", 4.0)]),
            (_make_hw("hal-hyd-2"), cities["Hyderabad"], [("sim.basic", 4.0)]),
            (_make_hw("hal-del-3"), cities["Delhi"], [("core.drafting", 4.0)]),
        ]),
        ("propulsion.eng@hal-defense.in", [
            (_make_hw("hal-pune-4"), cities["Pune"], [("core.assembly", 4.0)]),
            (_make_hw("hal-blr-5"), cities["Bengaluru"], [("render.basic", 4.0)]),
            (_make_hw("hal-bom-6"), cities["Mumbai"], [("sim.basic", 3.5)]),
        ]),
    ]
    for d in range(14, 0, -1):
        base = (now - timedelta(days=d)).replace(hour=4, minute=0, second=0, microsecond=0)
        for email, devs in def_creds:
            for idx, (hw, net, feats) in enumerate(devs):
                _emit_session(all_events, api_url, "acct_defense_sharing", "lic_def_01",
                              email, hw, net, base + timedelta(minutes=25 * idx), 150, feats)

    # 5. Compliance Drift A: Academic -> Commercial (6 seats, 85% discount gap)
    register_account(api_url, "acct_academic_drift", "lic_acad_01",
                     "GLAU Commercial Spinout (Academic -> Commercial)",
                     "research.lead@glau-commercial-spinout.com",
                     industry="Education", size_band="6-20", tier="academic", seats=6,
                     city=local_net["geo_city"], country=local_net["geo_country"], renewal_days=240)
    acad_hw = get_hardware_info(salt="academic-drift")
    corp_net = {**local_net, "asn_type": "corporate", "asn": 13335}
    for d in range(20, 0, -1):
        base = (now - timedelta(days=d)).replace(hour=3, minute=30, second=0, microsecond=0)
        for slot in range(4):
            _emit_session(all_events, api_url, "acct_academic_drift", "lic_acad_01",
                          f"eng{slot}@glau-commercial-spinout.com",
                          acad_hw if slot == 0 else _make_hw(f"acad-corp-{slot}"), corp_net,
                          base + timedelta(hours=2 * slot), 90,
                          [("core.modeling", 3.0), ("core.drafting", 2.0), ("sim.basic", 2.0)],
                          tier="academic")

    # 6. Compliance Drift B: Evaluation -> Production (5 seats, 100% commercial gap)
    register_account(api_url, "acct_eval_drift", "lic_eval_01",
                     "NovaTech Robotics (Evaluation -> Production)",
                     "pipeline@novatech-robotics.com",
                     industry="Robotics & Automation", size_band="1-5", tier="evaluation", seats=5,
                     city="Bengaluru", country="IN", renewal_days=240)
    eval_corp = {**cities["Bengaluru"], "asn_type": "corporate", "asn": 134560}
    for d in range(16, 0, -1):
        base = (now - timedelta(days=d)).replace(hour=1, minute=0, second=0, microsecond=0)
        for slot in range(4):
            _emit_session(all_events, api_url, "acct_eval_drift", "lic_eval_01",
                          f"prod{slot}@novatech-robotics.com",
                          _make_hw(f"novatech-prod-{slot}", "Ubuntu 24.04"), eval_corp,
                          base + timedelta(hours=3 * slot), 120,
                          [("core.modeling", 4.0), ("sim.basic", 3.0)], tier="evaluation")

    # 7. Strategic Enterprise Feature Overuse (ARR $85k -> A5 guardrail suppressed)
    register_account(api_url, "acct_enterprise_overuse", "lic_ent_01",
                     "Apex Heavy Industries (Strategic Enterprise)",
                     "design.ops@apexheavy.com",
                     industry="Manufacturing", size_band="21+", arr=85000.0,
                     tier="standard", seats=5, city="Mumbai", country="IN", renewal_days=270)
    for d in range(16, 0, -1):
        base = (now - timedelta(days=d)).replace(hour=4, minute=0, second=0, microsecond=0)
        for u in range(5):
            _emit_session(all_events, api_url, "acct_enterprise_overuse", "lic_ent_01",
                          f"designer{u}@apexheavy.com", _make_hw(f"apex-ws-{u}"), cities["Mumbai"],
                          base + timedelta(minutes=10 * u), 90,
                          [("core.modeling", 2.0), ("sim.cfd_solver", 4.0), ("render.photoreal", 3.0)])

    print(f"  [*] Transmitting {len(all_events):,} HMAC-SHA256 signed events across 11 accounts...")
    res = post_events_chunked(api_url, all_events, chunk_size=1000)
    print(f"  [+] Batch Ingest Result: {res}")

    # Send one final live real-time session from the user's Mac right now
    live = TelemetrySession(api_url, "acct_achintya", "lic_achintya", "achintya@gla.ac.in",
                            hw=local_hw, net=local_net)
    live_end = datetime.now(timezone.utc)
    live.start(ts=live_end - timedelta(minutes=20))
    live.feature_use("core.modeling", 1.5, ts=live_end - timedelta(minutes=10))
    live.heartbeat(1, ts=live_end - timedelta(minutes=5))
    live.end(2, ts=live_end)
    print("\n[OK] Full concrete proof telemetry dataset ingested via signed gateway!")


def check_status(api_url: str) -> None:
    h = _http_json(f"{api_url.rstrip('/')}/health")
    if "error" in h:
        print(f"Could not connect to API: {h['error']}")
        return
    print(f"\n[API Status]: {h['status']} | Version: {h.get('version')} | Latest Run: {h.get('latest_run')}")
    res = _http_json(f"{api_url.rstrip('/')}/v1/alerts?limit=5")
    alerts = res.get("alerts", [])
    print(f"[Open Alerts]: Found {len(alerts)} alerts shown (top 5 by priority).")
    for a in alerts[:5]:
        acct_label = a.get("account_name") or a["account_id"]
        print(f"  * [{a['severity'].upper()}] {acct_label} - {a['misuse_class']} "
              f"(P={a['p_abuse']:.2f}, EV=${a['expected_leakage']:,.0f})")


def main():
    parser = argparse.ArgumentParser(description="LicenseGuard AI Dummy Client")
    parser.add_argument("--api", default=DEFAULT_API, help="LicenseGuard API endpoint")
    parser.add_argument("--mode", choices=["1", "2", "3", "4", "5", "6", "7", "proof"],
                        help="Run a single mode non-interactively and exit")
    parser.add_argument("--member", default="1", choices=list(TEAM_MEMBERS),
                        help="Team member profile [1-5] for Mode 1")
    parser.add_argument("--duration", type=int, default=None,
                        help="Seconds to keep session open in Mode 1/4 non-interactively")
    parser.add_argument("--trigger-run", action="store_true",
                        help="Trigger detection pipeline after generating telemetry")
    args = parser.parse_args()

    api_url = args.api
    hw = get_hardware_info()

    print("\n" + "=" * 70)
    print("   LicenseGuard AI - Device Telemetry & Demonstration Client")
    print("   GLA University x Thales Problem Statement Demo")
    print("=" * 70)
    print(f" Local Machine : {hw['hostname']} ({hw['os']})")
    print(f" Hardware ID   : {hw['hardware_id']}")
    print(f" API Endpoint  : {api_url}")
    print("=" * 70)

    if args.mode:
        if args.mode == "1":
            run_normal_session(api_url, args.member, duration=args.duration or 2)
        elif args.mode == "2":
            demo_credential_sharing(api_url)
        elif args.mode == "3":
            demo_compliance_drift(api_url)
        elif args.mode == "4":
            net = get_public_network_info()
            register_account(api_url, "acct_demo_runner", "lic_demo_01",
                             "Demo Runner (Local Machine)", "operator@example.com",
                             city=net["geo_city"], country=net["geo_country"])
            sess = TelemetrySession(api_url, "acct_demo_runner", "lic_demo_01", "operator@example.com", net=net)
            sess.start()
            loops = max(1, (args.duration or 6) // 2)
            for count in range(1, loops + 1):
                time.sleep(2)
                sess.heartbeat(count)
                sess.feature_use("core.modeling", 0.5)
            sess.end(loops)
        elif args.mode == "5":
            check_status(api_url)
        elif args.mode == "6":
            trigger_detection(api_url, wait=True)
        elif args.mode in ("7", "proof"):
            demo_concrete_proof(api_url)

        if args.trigger_run and args.mode in ("1", "2", "3", "4", "7", "proof"):
            trigger_detection(api_url, wait=True)
            check_status(api_url)
        return

    while True:
        print("\nSelect a telemetry demonstration mode:")
        print("  [1] Normal Work Session (Send genuine device telemetry)")
        print("  [2] Simulate Credential Sharing (Multi-device concurrent usage)")
        print("  [3] Simulate Compliance Drift (Academic/Non-prod -> Commercial)")
        print("  [4] Run Background Telemetry Daemon (Sends heartbeats in a loop)")
        print("  [5] Check Live System Status & Open Alerts")
        print("  [6] Run Detection Pipeline Now")
        print("  [7] Generate Full Concrete Proof Dataset (Multi-Week Team + Thales Scenarios)")
        print("  [0] Exit")

        choice = input("\nEnter choice [0-7]: ").strip()
        if choice == "0":
            print("Exiting. Bye!")
            break
        elif choice == "1":
            print("\nSelect Team Member Profile:")
            for k, (name, email, _campus) in TEAM_MEMBERS.items():
                print(f"  [{k}] {name} ({email})")
            m_choice = input("Select member [1-5, default 1]: ").strip() or "1"
            run_normal_session(api_url, m_choice)
        elif choice == "2":
            demo_credential_sharing(api_url)
        elif choice == "3":
            demo_compliance_drift(api_url)
        elif choice == "4":
            print("\nStarting Telemetry Loop (Press Ctrl+C to stop)...")
            net = get_public_network_info()
            register_account(api_url, "acct_demo_runner", "lic_demo_01",
                             "Demo Runner (Local Machine)", "operator@example.com",
                             city=net["geo_city"], country=net["geo_country"])
            sess = TelemetrySession(api_url, "acct_demo_runner", "lic_demo_01", "operator@example.com", net=net)
            sess.start()
            count = 1
            try:
                while True:
                    time.sleep(3)
                    sess.heartbeat(count)
                    sess.feature_use("core.modeling", 0.5)
                    print(f"  -> Heartbeat #{count} sent...")
                    count += 1
            except KeyboardInterrupt:
                sess.end(count)
                print("\nStopped.")
        elif choice == "5":
            check_status(api_url)
        elif choice == "6":
            trigger_detection(api_url, wait=True)
        elif choice == "7":
            demo_concrete_proof(api_url)
        else:
            print("Invalid choice, please select 0-7.")


if __name__ == "__main__":
    main()
