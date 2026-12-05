"""Turn raw events into sessions and per-session feature usage."""
from __future__ import annotations

import pandas as pd

SESSION_COLS = [
    "session_id", "account_id", "license_id", "license_model", "product_id", "user_ref", "user_domain",
    "fp_hash", "fp_components_hash", "vm_uuid_hash", "is_vm", "is_terminal_server", "is_container",
    "headless", "ip24", "asn", "asn_type", "city", "country", "lat", "lon", "is_vpn", "is_hosting",
    "sdk_checksum_ok", "sig_ok", "ts",
]


def build_sessions(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (sessions, feature_use) data frames.

    ``sessions`` has one row per session with start, end, duration and device key.
    ``feature_use`` has one row per feature.use event (session_id, feature_code, qty).
    """
    ev = events
    starts = ev.loc[ev["event_type"] == "session.start", SESSION_COLS].rename(columns={"ts": "start"})
    ends = ev.loc[ev["event_type"] == "session.end", ["session_id", "ts", "heartbeat_count"]].rename(
        columns={"ts": "end"})
    s = starts.merge(ends, on="session_id", how="left")
    s["end"] = s["end"].fillna(s["start"] + pd.Timedelta(minutes=30))
    s["minutes"] = (s["end"] - s["start"]).dt.total_seconds() / 60.0
    s["heartbeat_count"] = s["heartbeat_count"].fillna(0).astype(int)
    for col in ["is_vm", "is_terminal_server", "is_container", "headless", "is_vpn", "is_hosting",
                "sdk_checksum_ok", "sig_ok"]:
        s[col] = s[col].fillna(False).astype(bool)
    s["device_key"] = s["fp_hash"].fillna("?") + ":" + s["vm_uuid_hash"].fillna("-")
    s["is_machine"] = s["headless"] | s["is_container"]
    # local calendar day (approximate time zone from longitude), so a working day is not split at UTC midnight
    # VPN / cloud sessions carry the exit node's location, so each login is anchored to the
    # median longitude of its own non-VPN sessions.
    real = s[~(s["is_vpn"] | s["is_hosting"])]
    home_lon = real.groupby("user_ref")["lon"].median()
    lon = s["user_ref"].map(home_lon).fillna(pd.to_numeric(s["lon"], errors="coerce")).fillna(0.0)
    offset = pd.to_timedelta((lon / 15.0).round(), unit="h")
    s["date"] = (s["start"] + offset).dt.floor("D")
    fu = ev.loc[ev["event_type"] == "feature.use", ["session_id", "account_id", "user_ref", "fp_hash",
                                                      "feature_code", "qty", "product_id", "license_id"]]
    return s.sort_values("start").reset_index(drop=True), fu.reset_index(drop=True)
