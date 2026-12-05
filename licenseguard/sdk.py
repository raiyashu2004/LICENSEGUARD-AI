"""Minimal client-side helper that mirrors what the licensing SDK does.

Normalises an event through the schema, then signs it, so the gateway can verify it:

    from licenseguard.sdk import signed_event
    payload = signed_event({...})
    requests.post(f"{api}/v1/events:batch", json={"events": [payload]})
"""
from __future__ import annotations

from typing import Any

from .privacy import sign_event
from .schemas import Event


def signed_event(payload: dict[str, Any], secret: str | None = None) -> dict[str, Any]:
    normalised = Event.model_validate(payload).model_dump(mode="json")
    normalised["integrity"]["sig"] = sign_event(normalised, secret)
    return normalised
