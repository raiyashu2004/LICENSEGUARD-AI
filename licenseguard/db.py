"""Database layer (SQLAlchemy Core).

Works with PostgreSQL + TimescaleDB in Docker, and with SQLite for quick local runs.
When the database is PostgreSQL with the TimescaleDB extension available, the
``events`` table is converted into a hypertable partitioned on ``ts``.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Iterable

import pandas as pd
from sqlalchemy import (Boolean, Column, DateTime, Float, Integer, MetaData, String, Table, Text,
                        create_engine, delete, insert, select, text, update)
from sqlalchemy.engine import Engine

from .config import DATA_DIR, settings

metadata = MetaData()

accounts = Table(
    "accounts", metadata,
    Column("account_id", String(40), primary_key=True),
    Column("name", String(120)),
    Column("industry", String(60)),
    Column("size_band", String(20)),
    Column("country", String(4)),
    Column("city", String(60)),
    Column("arr", Float),
    Column("renewal_date", DateTime),
    Column("email_domain_ref", String(40)),
    # Ground truth for the synthetic demo only. Never used as a model feature.
    Column("persona", String(40)),
    Column("is_abuse", Boolean),
)

licenses = Table(
    "licenses", metadata,
    Column("license_id", String(40), primary_key=True),
    Column("account_id", String(40), index=True),
    Column("product_id", String(40)),
    Column("license_model", String(20)),
    Column("tier", String(20)),
    Column("quantity", Integer),          # seats / concurrent seats / nodes
    Column("term_end", DateTime),
)

events = Table(
    "events", metadata,
    Column("event_id", String(40), primary_key=True),
    Column("ts", DateTime, primary_key=True),
    Column("event_type", String(30), index=True),
    Column("tenant_id", String(40)),
    Column("product_id", String(40)),
    Column("product_version", String(20)),
    Column("license_id", String(40), index=True),
    Column("license_model", String(20)),
    Column("account_id", String(40), index=True),
    Column("user_ref", String(40)),
    Column("user_domain", String(40)),
    Column("fp_hash", String(40), index=True),
    Column("fp_components_hash", String(40)),
    Column("os", String(40)),
    Column("is_vm", Boolean),
    Column("vm_uuid_hash", String(40)),
    Column("is_terminal_server", Boolean),
    Column("is_container", Boolean),
    Column("headless", Boolean),
    Column("ip24", String(24)),
    Column("asn", Integer),
    Column("asn_type", String(16)),
    Column("city", String(60)),
    Column("country", String(4)),
    Column("lat", Float),
    Column("lon", Float),
    Column("is_vpn", Boolean),
    Column("is_hosting", Boolean),
    Column("session_id", String(40), index=True),
    Column("feature_code", String(40)),
    Column("qty", Float),
    Column("heartbeat_count", Integer),
    Column("payment_fp", String(40), index=True),
    Column("seq", Integer),
    Column("sig_ok", Boolean),
    Column("sdk_checksum_ok", Boolean),
    Column("debugger_detected", Boolean),
    Column("consent_basis", String(30)),
)

environments = Table(
    "environments", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("account_id", String(40), index=True),
    Column("env_type", String(30)),     # vdi | ci | vpn | travel | lab
    Column("note", Text),
    Column("created_at", DateTime),
)

runs = Table(
    "runs", metadata,
    Column("run_id", String(40), primary_key=True),
    Column("created_at", DateTime),
    Column("phase", String(20)),
    Column("n_accounts", Integer),
    Column("metrics_json", Text),
)

scores = Table(
    "scores", metadata,
    Column("run_id", String(40), primary_key=True),
    Column("account_id", String(40), primary_key=True),
    Column("p_abuse", Float),
    Column("confidence", Float),
    Column("priority", Float),
    Column("severity", String(12)),
    Column("misuse_class", String(30)),
    Column("components_json", Text),
    Column("features_json", Text),
)

alerts = Table(
    "alerts", metadata,
    Column("alert_id", String(40), primary_key=True),
    Column("run_id", String(40), index=True),
    Column("account_id", String(40), index=True),
    Column("created_at", DateTime),
    Column("status", String(20)),           # open | actioned | resolved
    Column("severity", String(12)),
    Column("p_abuse", Float),
    Column("confidence", Float),
    Column("priority", Float),
    Column("misuse_class", String(30)),
    Column("sharing_type", String(20)),
    Column("seats", Integer),
    Column("est_humans", Float),
    Column("est_humans_low", Float),
    Column("est_humans_high", Float),
    Column("leakage_p10", Float),
    Column("leakage_p50", Float),
    Column("leakage_p90", Float),
    Column("expected_leakage", Float),
    Column("recoverable", Float),
    Column("pipeline_value", Float),
    Column("action_code", String(4)),
    Column("action_ev", Float),
    Column("alt_action_code", String(4)),
    Column("alt_action_ev", Float),
    Column("requires_approval", Boolean),
    Column("approved_by", String(80)),
    Column("reason_codes_json", Text),
    Column("explanation_json", Text),
    Column("evidence_json", Text),
)

dispositions = Table(
    "dispositions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("alert_id", String(40), index=True),
    Column("account_id", String(40), index=True),
    Column("label", String(30)),   # confirmed | benign_explained | false_positive
    Column("reason", Text),
    Column("env_type", String(30)),
    Column("analyst", String(80)),
    Column("created_at", DateTime),
)


@lru_cache(maxsize=4)
def get_engine(url: str | None = None) -> Engine:
    url = url or settings.database_url
    if url.startswith("sqlite"):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        return create_engine(url, future=True, connect_args={"check_same_thread": False})
    return create_engine(url, future=True, pool_pre_ping=True)


def init_db(engine: Engine | None = None, drop: bool = False) -> Engine:
    engine = engine or get_engine()
    if drop:
        metadata.drop_all(engine)
    metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_events_fp_hash ON events (fp_hash)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_events_payment_fp ON events (payment_fp)"))
    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            try:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS timescaledb"))
                conn.execute(text(
                    "SELECT create_hypertable('events', 'ts', if_not_exists => TRUE, migrate_data => TRUE)"))
            except Exception:  # TimescaleDB not installed: plain PostgreSQL is fine
                pass
    return engine


def write_df(df: pd.DataFrame, table: str, engine: Engine | None = None, chunksize: int = 5000) -> None:
    engine = engine or get_engine()
    if df.empty:
        return
    method = _pg_copy if engine.dialect.name == "postgresql" else None
    tbl = metadata.tables.get(table)
    if tbl is not None:
        df = df.copy()
        for col in tbl.columns:
            if isinstance(col.type, Integer) and col.name in df and df[col.name].dtype.kind == "f":
                df[col.name] = df[col.name].round().astype("Int64")
    df.to_sql(table, engine, if_exists="append", index=False, chunksize=chunksize, method=method)


def _pg_copy(table, conn, keys, data_iter) -> None:
    """pandas.to_sql method that streams rows with PostgreSQL COPY (much faster than INSERT)."""
    import csv
    import io

    dbapi_conn = conn.connection
    with dbapi_conn.cursor() as cur:
        buf = io.StringIO()
        csv.writer(buf).writerows(data_iter)
        buf.seek(0)
        columns = ", ".join(f'"{k}"' for k in keys)
        name = f'"{table.schema}"."{table.name}"' if table.schema else f'"{table.name}"'
        cur.copy_expert(f"COPY {name} ({columns}) FROM STDIN WITH CSV", buf)


def read_df(query: str, engine: Engine | None = None, params: dict | None = None) -> pd.DataFrame:
    engine = engine or get_engine()
    with engine.connect() as conn:
        return pd.read_sql(text(query), conn, params=params)


def clear_tables(names: Iterable[str], engine: Engine | None = None) -> None:
    engine = engine or get_engine()
    with engine.begin() as conn:
        for name in names:
            conn.execute(delete(metadata.tables[name]))


def latest_run_id(engine: Engine | None = None) -> str | None:
    engine = engine or get_engine()
    with engine.connect() as conn:
        row = conn.execute(select(runs.c.run_id).order_by(runs.c.created_at.desc()).limit(1)).first()
    return row[0] if row else None


def insert_row(table: Table, row: dict[str, Any], engine: Engine | None = None) -> None:
    engine = engine or get_engine()
    with engine.begin() as conn:
        conn.execute(insert(table), [row])


def update_row(table: Table, key_col: str, key: Any, values: dict[str, Any],
               engine: Engine | None = None) -> int:
    engine = engine or get_engine()
    with engine.begin() as conn:
        res = conn.execute(update(table).where(table.c[key_col] == key).values(**values))
    return res.rowcount


def loads(value: str | None, default: Any = None) -> Any:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default
