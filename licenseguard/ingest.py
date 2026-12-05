"""Ingestion gateway: validate, verify signature, pseudonymise, store."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
from sqlalchemy import select

from . import catalog, db
from .privacy import domain_ref_from_email, pseudonym, truncate_ip, user_ref_from_email, verify_event
from .schemas import Event


def _infer_tier(ev: Event) -> str:
    lid = ev.license_id.lower()
    aid = ev.account_id.lower()
    email = (ev.user_email or "").lower()
    if ev.license_model == "trial":
        return "trial"
    if "acad" in lid or "academic" in aid or email.endswith(".edu") or ".ac." in email or "glau" in email:
        return "academic"
    return "standard"


def _ensure_accounts_and_licenses(events: list[Event], engine) -> None:
    """Provision default account and license rows for previously unseen live telemetry IDs."""
    if not events:
        return
    acct_ids = list({e.account_id for e in events})
    lic_ids = list({e.license_id for e in events})
    with engine.connect() as conn:
        known_accts = set(conn.execute(select(db.accounts.c.account_id).where(
            db.accounts.c.account_id.in_(acct_ids))).scalars())
        known_lics = set(conn.execute(select(db.licenses.c.license_id).where(
            db.licenses.c.license_id.in_(lic_ids))).scalars())

    now = datetime.now(timezone.utc).replace(tzinfo=None).replace(microsecond=0)
    new_accts, new_lics = [], []
    seen_accts, seen_lics = set(known_accts), set(known_lics)
    for ev in events:
        tier = _infer_tier(ev)
        if ev.account_id not in seen_accts:
            seen_accts.add(ev.account_id)
            dom = ev.user_domain or (domain_ref_from_email(ev.user_email) if ev.user_email else "d_live")
            arr = 0.0 if ev.license_model == "trial" else catalog.annual_price(ev.product_id, tier, 1)
            new_accts.append({
                "account_id": ev.account_id,
                "name": ev.account_id.replace("acct_", "").replace("_", " ").title(),
                "industry": "Education" if tier == "academic" else "Technology",
                "size_band": "1-5",
                "country": ev.network.geo_country or "IN",
                "city": ev.network.geo_city or "Mathura",
                "arr": arr,
                "renewal_date": now + timedelta(days=180),
                "email_domain_ref": dom,
                "persona": "live_telemetry",
                "is_abuse": False,
            })
        if ev.license_id not in seen_lics:
            seen_lics.add(ev.license_id)
            new_lics.append({
                "license_id": ev.license_id,
                "account_id": ev.account_id,
                "product_id": ev.product_id,
                "license_model": ev.license_model,
                "tier": tier,
                "quantity": 1,
                "term_end": now + timedelta(days=180),
            })
    if new_accts:
        db.write_df(pd.DataFrame(new_accts), "accounts", engine)
    if new_lics:
        db.write_df(pd.DataFrame(new_lics), "licenses", engine)


def flatten(ev: Event, sig_ok: bool) -> dict:
    d, n, i = ev.device, ev.network, ev.integrity
    fp = d.fp_hash or (pseudonym(d.hardware_id, prefix="fp_") if d.hardware_id else None)
    ip24 = n.ip24 or (truncate_ip(n.ip) if n.ip else None)
    user_ref = ev.user_ref or (user_ref_from_email(ev.user_email) if ev.user_email else None)
    user_domain = ev.user_domain or (domain_ref_from_email(ev.user_email) if ev.user_email else None)
    return {
        "event_id": ev.event_id, "ts": ev.ts.replace(tzinfo=None), "event_type": ev.event_type,
        "tenant_id": ev.tenant_id, "product_id": ev.product_id, "product_version": ev.product_version,
        "license_id": ev.license_id, "license_model": ev.license_model, "account_id": ev.account_id,
        "user_ref": user_ref, "user_domain": user_domain, "fp_hash": fp,
        "fp_components_hash": d.fp_components_hash, "os": d.os, "is_vm": d.is_vm, "vm_uuid_hash": d.vm_uuid_hash,
        "is_terminal_server": d.is_terminal_server, "is_container": d.is_container, "headless": d.headless,
        "ip24": ip24, "asn": n.asn, "asn_type": n.asn_type, "city": n.geo_city, "country": n.geo_country,
        "lat": n.lat, "lon": n.lon, "is_vpn": n.asn_type == "vpn", "is_hosting": n.asn_type == "hosting",
        "session_id": ev.session_id, "feature_code": ev.feature.code if ev.feature else None,
        "qty": ev.feature.qty if ev.feature else None, "heartbeat_count": ev.heartbeat_count,
        "payment_fp": ev.payment_fp, "seq": i.seq, "sig_ok": sig_ok, "sdk_checksum_ok": i.sdk_checksum_ok,
        "debugger_detected": i.debugger_detected, "consent_basis": ev.consent_basis,
    }


def ingest(events: list[Event], engine=None) -> dict:
    engine = engine or db.get_engine()
    ids = [e.event_id for e in events]
    with engine.connect() as conn:
        existing = set(conn.execute(select(db.events.c.event_id).where(db.events.c.event_id.in_(ids))).scalars())
    rows, sig_fail, dup, seen = [], 0, 0, set()
    for ev in events:
        if ev.event_id in existing or ev.event_id in seen:
            dup += 1
            continue
        seen.add(ev.event_id)
        ok = verify_event(ev.model_dump(mode="json"))
        sig_fail += 0 if ok else 1
        rows.append(flatten(ev, ok))
    db.write_df(pd.DataFrame(rows), "events", engine)
    _ensure_accounts_and_licenses(events, engine)
    return {"received": len(events), "stored": len(rows), "duplicates": dup, "signature_failures": sig_fail}
