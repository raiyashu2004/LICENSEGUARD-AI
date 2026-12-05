"""LicenseGuard AI REST API (FastAPI).

Run locally:  uvicorn licenseguard.api.main:app --reload
Interactive docs at /docs.
"""
from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from .. import __version__, catalog, db  # noqa: E402
from ..feedback import record_disposition  # noqa: E402
from ..ingest import ingest  # noqa: E402
from ..privacy import domain_ref_from_email  # noqa: E402
from ..schemas import AccountUpsert, ApprovalIn, DispositionIn, EnvironmentIn, EventBatch, IngestResult  # noqa: E402



@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="LicenseGuard AI", version=__version__, lifespan=lifespan,
              description="Anomaly detection for software licence misuse and revenue leakage.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_run_lock = threading.Lock()
_run_state: dict = {"status": "idle"}


def _alert_out(row: dict, full: bool = False) -> dict:
    out = {k: row[k] for k in ["alert_id", "run_id", "account_id", "status", "severity", "p_abuse", "confidence",
                               "priority", "misuse_class", "sharing_type", "seats", "est_humans", "est_humans_low",
                               "est_humans_high", "leakage_p10", "leakage_p50", "leakage_p90", "expected_leakage",
                               "recoverable", "pipeline_value", "action_code", "action_ev", "alt_action_code",
                               "alt_action_ev", "requires_approval", "approved_by"]}
    out["created_at"] = str(row["created_at"])
    out["reason_codes"] = db.loads(row["reason_codes_json"], [])
    if full:
        out["explanation"] = db.loads(row["explanation_json"], {})
        out["evidence"] = db.loads(row["evidence_json"], {})
    return out


def _get_alert(alert_id: str) -> dict:
    df = db.read_df("SELECT * FROM alerts WHERE alert_id = :a", params={"a": alert_id})
    if df.empty:
        raise HTTPException(404, f"Alert {alert_id} not found")
    return df.iloc[0].to_dict()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "latest_run": db.latest_run_id()}


@app.post("/v1/events:batch", response_model=IngestResult)
def post_events(batch: EventBatch) -> dict:
    """Ingest signed telemetry events (idempotent on event_id)."""
    if len(batch.events) > 10000:
        raise HTTPException(413, "At most 10,000 events per batch")
    return ingest(batch.events)


@app.post("/v1/accounts")
def upsert_account(body: AccountUpsert) -> dict:
    """Register or update account and license metadata for live telemetry clients."""
    now = datetime.now(timezone.utc).replace(tzinfo=None).replace(microsecond=0)
    arr = body.arr if body.arr is not None else (
        0.0 if body.license_model == "trial" else catalog.annual_price(body.product_id, body.tier, body.seats)
    )
    acct_row = {
        "name": body.name or body.account_id.replace("acct_", "").replace("_", " ").title(),
        "industry": body.industry,
        "size_band": body.size_band,
        "country": body.country,
        "city": body.city,
        "arr": arr,
        "renewal_date": now + timedelta(days=body.renewal_days),
        "email_domain_ref": domain_ref_from_email(body.email) if body.email else "d_live",
        "persona": "live_telemetry",
        "is_abuse": False,
    }
    if db.update_row(db.accounts, "account_id", body.account_id, acct_row) == 0:
        db.insert_row(db.accounts, {"account_id": body.account_id, **acct_row})

    if body.license_id:
        lic_row = {
            "account_id": body.account_id,
            "product_id": body.product_id,
            "license_model": body.license_model,
            "tier": body.tier,
            "quantity": body.seats,
            "term_end": now + timedelta(days=body.renewal_days),
        }
        if db.update_row(db.licenses, "license_id", body.license_id, lic_row) == 0:
            db.insert_row(db.licenses, {"license_id": body.license_id, **lic_row})

    return {"ok": True, "account_id": body.account_id, "license_id": body.license_id}


@app.get("/v1/alerts")
def list_alerts(status: Optional[Literal["open", "actioned", "resolved"]] = None,
                severity: Optional[Literal["low", "medium", "high", "critical"]] = None,
                misuse_class: Optional[str] = None, min_priority: float = 0.0,
                limit: int = Query(50, le=500), run_id: Optional[str] = None) -> dict:
    run_id = run_id or db.latest_run_id()
    if run_id is None:
        return {"run_id": None, "alerts": []}
    q = "SELECT * FROM alerts WHERE run_id = :r AND priority >= :p"
    params: dict = {"r": run_id, "p": min_priority}
    for col, val in (("status", status), ("severity", severity), ("misuse_class", misuse_class)):
        if val:
            q += f" AND {col} = :{col}"
            params[col] = val
    q += " ORDER BY priority DESC LIMIT :lim"
    params["lim"] = limit
    df = db.read_df(q, params=params)
    return {"run_id": run_id, "count": len(df), "alerts": [_alert_out(r) for r in df.to_dict("records")]}


@app.get("/v1/alerts/{alert_id}")
def get_alert(alert_id: str) -> dict:
    return _alert_out(_get_alert(alert_id), full=True)


@app.get("/v1/alerts/{alert_id}/explanation")
def get_explanation(alert_id: str, audience: Literal["analyst", "sales", "customer"] = "analyst") -> dict:
    expl = db.loads(_get_alert(alert_id)["explanation_json"], {})
    return {"alert_id": alert_id, "audience": audience, "explanation": expl.get(audience, {}),
            "leakage": expl.get("leakage"), "action": expl.get("action")}


@app.post("/v1/alerts/{alert_id}/disposition")
def post_disposition(alert_id: str, body: DispositionIn) -> dict:
    alert = _get_alert(alert_id)
    row = record_disposition(alert_id, alert["account_id"], body.label, body.reason, body.env_type, body.analyst)
    row["created_at"] = str(row["created_at"])
    return {"ok": True, "disposition": row}


@app.post("/v1/actions/{alert_id}/approve")
def approve_action(alert_id: str, body: ApprovalIn) -> dict:
    alert = _get_alert(alert_id)
    db.update_row(db.alerts, "alert_id", alert_id, {"approved_by": body.approver, "status": "actioned"})
    return {"ok": True, "alert_id": alert_id, "action_code": alert["action_code"], "approved_by": body.approver}


@app.post("/v1/accounts/{account_id}/score")
def score_account_fast(account_id: str, run_id: Optional[str] = None) -> dict:
    """Fast incremental L1+L4 scoring for a single live account."""
    from ..pipeline import score_single_account
    try:
        return score_single_account(account_id, run_id=run_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc))


@app.get("/v1/accounts/{account_id}/risk")
def account_risk(account_id: str, run_id: Optional[str] = None) -> dict:
    run_id = run_id or db.latest_run_id()
    df = db.read_df("SELECT * FROM scores WHERE run_id = :r AND account_id = :a",
                    params={"r": run_id, "a": account_id})
    if df.empty:
        raise HTTPException(404, f"No score for {account_id} in {run_id}")
    r = df.iloc[0].to_dict()
    return {"account_id": account_id, "run_id": run_id, "p_abuse": r["p_abuse"], "confidence": r["confidence"],
            "priority": r["priority"], "severity": r["severity"], "misuse_class": r["misuse_class"],
            "components": db.loads(r["components_json"], {})}


@app.post("/v1/accounts/{account_id}/environments")
def declare_environment(account_id: str, body: EnvironmentIn) -> dict:
    db.insert_row(db.environments, {"account_id": account_id, "env_type": body.env_type, "note": body.note,
                                    "created_at": datetime.now(timezone.utc).replace(tzinfo=None).replace(microsecond=0)})
    return {"ok": True, "account_id": account_id, "env_type": body.env_type}


@app.get("/v1/runs")
def list_runs(limit: int = 20) -> dict:
    df = db.read_df("SELECT run_id, created_at, phase, n_accounts, metrics_json FROM runs "
                    "ORDER BY created_at DESC, run_id DESC LIMIT :l", params={"l": limit})
    return {"runs": [{"run_id": r["run_id"], "created_at": str(r["created_at"]), "phase": r["phase"],
                      "n_accounts": r["n_accounts"], "summary": db.loads(r["metrics_json"], {})}
                     for r in df.to_dict("records")]}


def _run_job() -> None:
    from ..pipeline import run_pipeline
    try:
        _run_state.update(status="running", started=str(datetime.now(timezone.utc).replace(tzinfo=None)))
        summary = run_pipeline()
        _run_state.update(status="done", summary={k: v for k, v in summary.items() if k != "metrics"})
    except Exception as exc:  # report, don't crash the server
        _run_state.update(status="failed", error=str(exc))
    finally:
        _run_lock.release()


@app.post("/v1/pipeline/run", status_code=202)
def trigger_run(background: BackgroundTasks) -> dict:
    if not _run_lock.acquire(blocking=False):
        raise HTTPException(409, "A run is already in progress")
    _run_state.update(status="running", started=str(datetime.now(timezone.utc).replace(tzinfo=None)))
    background.add_task(_run_job)
    return {"status": "started"}


@app.get("/v1/pipeline/status")
def run_status() -> dict:
    return _run_state
