"""Runtime settings, read from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: _env(
        "DATABASE_URL", f"sqlite:///{(DATA_DIR / 'licenseguard.db').as_posix()}"))
    # Shared secret used by the client SDK to sign events (HMAC-SHA256).
    sdk_secret: str = field(default_factory=lambda: _env("SDK_SECRET", "dev-sdk-secret-change-me"))
    # Tenant salt for pseudonymising e-mails and hardware IDs.
    pseudonym_salt: str = field(default_factory=lambda: _env("PSEUDONYM_SALT", "dev-salt-change-me"))
    mlflow_tracking_uri: str = field(default_factory=lambda: _env(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(DATA_DIR / 'mlflow.db').as_posix()}"))
    tenant_id: str = field(default_factory=lambda: _env("TENANT_ID", "isv_demo"))

    # Scoring
    alert_threshold: float = float(_env("ALERT_THRESHOLD", "0.30"))
    benign_beta: float = float(_env("BENIGN_BETA", "0.6"))
    min_labels_for_supervised: int = int(_env("MIN_LABELS_FOR_SUPERVISED", "60"))
    analyst_capacity_k: int = int(_env("ANALYST_CAPACITY_K", "50"))

    # Action guardrails
    enforcement_arr_limit: float = float(_env("ENFORCEMENT_ARR_LIMIT", "50000"))
    enforcement_renewal_days: int = int(_env("ENFORCEMENT_RENEWAL_DAYS", "120"))


settings = Settings()

# Expert weights for the noisy-OR fusion (L1 rules, L4 graph, L3 ML, L2 baselines).
FUSION_WEIGHTS = {
    "rule": 0.9,
    "graph": 0.7,
    "ml": 0.6,
    "baseline": 0.4,
}

SEVERITY_BANDS = [
    (0.85, "critical"),
    (0.60, "high"),
    (0.30, "medium"),
    (0.0, "low"),
]
