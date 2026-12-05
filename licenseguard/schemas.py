"""Canonical telemetry event schema (v1.2) and API models."""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

EventType = Literal["license.validate", "license.activate", "license.deactivate", "session.start",
                    "session.heartbeat", "session.end", "feature.use", "checkout", "checkin",
                    "checkout.denied", "tamper.signal", "trial.start"]
LicenseModel = Literal["named_user", "floating", "node_locked", "consumption", "saas_seat", "site", "trial"]


class Device(BaseModel):
    fp_hash: Optional[str] = None
    hardware_id: Optional[str] = Field(None, description="Raw hardware ID; pseudonymised at ingestion")
    fp_components_hash: Optional[str] = None
    os: Optional[str] = None
    is_vm: bool = False
    vm_uuid_hash: Optional[str] = None
    is_terminal_server: bool = False
    is_container: bool = False
    headless: bool = False


class Network(BaseModel):
    ip: Optional[str] = Field(None, description="Raw IP; truncated to /24 at ingestion")
    ip24: Optional[str] = None
    asn: Optional[int] = None
    asn_type: Optional[Literal["isp", "corporate", "vpn", "hosting"]] = None
    geo_city: Optional[str] = None
    geo_country: Optional[str] = None
    lat: Optional[float] = None
    lon: Optional[float] = None


class Feature(BaseModel):
    code: str
    qty: float = 1.0
    unit: Optional[str] = None


class Integrity(BaseModel):
    seq: int = 0
    nonce: Optional[str] = None
    sig: Optional[str] = None
    sdk_checksum_ok: bool = True
    debugger_detected: bool = False


class Event(BaseModel):
    schema_version: str = "1.2"
    event_id: str
    event_type: EventType
    ts: datetime
    tenant_id: Optional[str] = None
    product_id: str
    product_version: Optional[str] = None
    license_id: str
    license_model: LicenseModel
    account_id: str
    user_email: Optional[str] = Field(None, description="Raw e-mail; pseudonymised at ingestion")
    user_ref: Optional[str] = None
    user_domain: Optional[str] = None
    device: Device = Device()
    network: Network = Network()
    session_id: Optional[str] = None
    feature: Optional[Feature] = None
    heartbeat_count: Optional[int] = None
    payment_fp: Optional[str] = None
    integrity: Integrity = Integrity()
    consent_basis: Optional[Literal["contract", "legitimate_interest", "consent"]] = "contract"


class EventBatch(BaseModel):
    events: list[Event]


class IngestResult(BaseModel):
    received: int
    stored: int
    duplicates: int
    signature_failures: int


class DispositionIn(BaseModel):
    label: Literal["confirmed", "benign_explained", "false_positive"]
    reason: str = ""
    env_type: Optional[Literal["vdi", "ci", "vpn", "travel", "lab"]] = None
    analyst: str = "analyst"


class EnvironmentIn(BaseModel):
    env_type: Literal["vdi", "ci", "vpn", "travel", "lab"]
    note: str = ""


class ApprovalIn(BaseModel):
    approver: str
    note: str = ""


class AccountUpsert(BaseModel):
    account_id: str
    name: Optional[str] = None
    industry: str = "Technology"
    size_band: str = "1-5"
    country: str = "IN"
    city: str = "Mathura"
    arr: Optional[float] = None
    renewal_days: int = 180
    email: Optional[str] = None
    license_id: Optional[str] = None
    product_id: str = "cad-pro"
    license_model: LicenseModel = "named_user"
    tier: str = "standard"
    seats: int = 1
