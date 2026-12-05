"""Edge pseudonymisation and event signing.

* E-mails, e-mail domains and hardware identifiers are replaced by keyed HMAC-SHA256
  pseudonyms (tenant-specific salt), so raw identifiers are never stored.
* IPv4 addresses are truncated to /24 before storage.
* Events are signed by the SDK with HMAC-SHA256 over a canonical JSON form; the
  ingestion gateway verifies the signature and records the result.
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
from typing import Any

from .config import settings


def pseudonym(value: str, salt: str | None = None, prefix: str = "") -> str:
    key = (salt or settings.pseudonym_salt).encode()
    digest = hmac.new(key, value.strip().lower().encode(), hashlib.sha256).hexdigest()[:20]
    return f"{prefix}{digest}"


def user_ref_from_email(email: str) -> str:
    return pseudonym(email, prefix="u_")


def domain_ref_from_email(email: str) -> str:
    domain = email.split("@", 1)[-1] if "@" in email else email
    return pseudonym(domain, prefix="d_")


def truncate_ip(ip: str) -> str:
    """Return the /24 (IPv4) or /48 (IPv6) network for an address."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        net = ipaddress.ip_network(ip, strict=False)
        return str(net)
    prefix = 24 if addr.version == 4 else 48
    return str(ipaddress.ip_network(f"{ip}/{prefix}", strict=False))


def canonical(payload: dict[str, Any]) -> bytes:
    data = {k: v for k, v in payload.items() if k != "integrity"}
    integ = dict(payload.get("integrity") or {})
    integ.pop("sig", None)
    data["integrity"] = integ
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode()


def sign_event(payload: dict[str, Any], secret: str | None = None) -> str:
    key = (secret or settings.sdk_secret).encode()
    return "hmac-sha256:" + hmac.new(key, canonical(payload), hashlib.sha256).hexdigest()


def verify_event(payload: dict[str, Any], secret: str | None = None) -> bool:
    sig = (payload.get("integrity") or {}).get("sig")
    if not sig:
        return False
    return hmac.compare_digest(sig, sign_event(payload, secret))
