"""Account-level feature engineering.

Produces one row per account with behavioural, entitlement, integrity and context
features, plus per-credential details kept for explanations.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import catalog
from .identity import credential_stats
from .sessions import build_sessions

# Features fed to the unsupervised models and to the supervised model.
MODEL_FEATURES = [
    "creds", "devices_per_cred_max", "devices_per_cred_mean", "humans_ratio", "humans_over_seats",
    "max_concurrency_per_cred", "overlap_ratio", "handoffs_per_30d", "impossible_travel", "span_p90_max",
    "cities_7d_max", "divergence_max", "device_growth", "peak_concurrency_ratio", "denied_rate",
    "active_nodes_ratio", "clone_family_max", "activations_per_day_max", "unentitled_share",
    "checksum_fail_rate", "no_heartbeat_rate", "foreign_domains", "foreign_countries",
    "sessions_per_seat_day", "share_terminal_server", "share_machine", "share_vpn", "share_hosting",
]


SEAT_ONLY_FEATURES = ["devices_per_cred_max", "devices_per_cred_mean", "humans_ratio", "humans_over_seats",
                      "max_concurrency_per_cred", "overlap_ratio", "handoffs_per_30d", "impossible_travel",
                      "span_p90_max", "cities_7d_max", "divergence_max", "device_growth", "sessions_per_seat_day"]


@dataclass
class FeatureSet:
    accounts: pd.DataFrame                    # one row per account (features + metadata)
    credentials: dict[str, list[dict]] = field(default_factory=dict)
    sessions: pd.DataFrame | None = None


def _floating_peaks(s: pd.DataFrame) -> tuple[int, float]:
    if s.empty:
        return 0, 0.0
    t0 = s["start"].to_numpy("datetime64[s]").astype("int64")
    t1 = s["end"].to_numpy("datetime64[s]").astype("int64")
    marks = np.concatenate([np.stack([t0, np.ones_like(t0)], 1), np.stack([t1, -np.ones_like(t1)], 1)])
    marks = marks[np.lexsort((marks[:, 1], marks[:, 0]))]
    levels = np.cumsum(marks[:, 1])
    day = marks[:, 0] // 86400
    peak = int(levels.max())
    daily = pd.Series(levels).groupby(day).max()
    return peak, float(np.percentile(daily, 95))


def build_features(events: pd.DataFrame, licenses: pd.DataFrame, accounts: pd.DataFrame,
                   environments: pd.DataFrame | None = None) -> FeatureSet:
    sessions, fu = build_sessions(events)
    fu = fu.merge(sessions[["session_id", "device_key"]], on="session_id", how="left")
    window_start, window_end = events["ts"].min(), events["ts"].max()
    window_days = max(1.0, (window_end - window_start).total_seconds() / 86400)
    window_mid = window_start + (window_end - window_start) / 2

    lic = licenses.set_index("account_id")
    acc = accounts.set_index("account_id")
    env = environments if environments is not None and not environments.empty else \
        pd.DataFrame(columns=["account_id", "env_type"])
    declared = env.groupby("account_id")["env_type"].apply(lambda x: sorted(set(x))).to_dict()

    activations = events[(events["event_type"] == "license.activate") & ~events["is_container"].fillna(False)
                         .astype(bool)]
    act_per_day = activations.groupby(["account_id", activations["ts"].dt.floor("D")]).size() \
        .groupby(level=0).max()
    denied = events[events["event_type"] == "checkout.denied"].groupby("account_id").size()
    start_events = events[events["event_type"] == "session.start"]
    starts_by_acct = dict(tuple(start_events[["account_id", "user_domain", "country"]].groupby("account_id")))

    rows, cred_details = [], {}
    sess_by_acct = dict(tuple(sessions.groupby("account_id")))
    fu_by_acct = dict(tuple(fu.groupby("account_id")))
    for account_id in acc.index:
        L = lic.loc[account_id]
        A = acc.loc[account_id]
        product, model, qty, tier = L["product_id"], L["license_model"], int(L["quantity"]), L["tier"]
        feats_all = catalog.all_features(product)
        s = sess_by_acct.get(account_id, sessions.iloc[0:0])
        f = fu_by_acct.get(account_id, fu.iloc[0:0])
        human = s[~s["is_machine"]] if not s.empty else s

        creds = []
        for user_ref, cs in s.groupby("user_ref"):
            creds.append(credential_stats(cs, f[f["user_ref"] == user_ref], feats_all, window_mid).as_dict())
        cdf = pd.DataFrame(creds)
        cred_details[account_id] = sorted(creds, key=lambda c: -c["est_mid"])[:8]

        def cmax(col, default=0.0):
            return float(cdf[col].max()) if not cdf.empty else default

        def csum(col):
            return float(cdf[col].sum()) if not cdf.empty else 0.0

        seat_like = model in ("named_user", "trial")
        est_low, est_mid, est_high = csum("est_low"), csum("est_mid"), csum("est_high")
        human_creds = int((cdf["n_human_devices"] > 0).sum()) if not cdf.empty else 0
        total_min = csum("total_minutes")

        peak, p95 = _floating_peaks(s) if model == "floating" else (0, 0.0)
        machine_like = s[s["is_vm"] & ~s["is_container"]] if not s.empty else s
        clone_family = int(machine_like.groupby("fp_components_hash")["vm_uuid_hash"].nunique().max()) \
            if not machine_like.empty else 0
        active_nodes = int(s.loc[~s["is_container"], "device_key"].nunique()) if not s.empty else 0

        entitled = catalog.entitled_features(product, tier)
        unent = f[~f["feature_code"].isin(entitled)] if not f.empty else f
        foreign = starts_by_acct.get(account_id, start_events.iloc[0:0][["account_id", "user_domain", "country"]])
        own_domain = A["email_domain_ref"]
        foreign = foreign[foreign["user_domain"] != own_domain]
        n_sess = max(1, len(s))
        long_sess = human[human["minutes"] >= 20] if not human.empty else human
        active_days = int(s["date"].nunique()) if not s.empty else 0

        row = {
            "account_id": account_id, "product_id": product, "license_model": model, "tier": tier,
            "seats": qty, "size_band": A["size_band"], "arr": float(A["arr"]), "renewal_date": A["renewal_date"],
            "country": A["country"], "city": A["city"],
            "creds": human_creds,
            "devices_per_cred_max": cmax("n_human_devices"),
            "devices_per_cred_mean": float(cdf.loc[cdf["n_human_devices"] > 0, "n_human_devices"].mean())
            if human_creds else 0.0,
            "est_humans_low": est_low, "est_humans_mid": est_mid, "est_humans_high": est_high,
            "humans_ratio": (est_mid / qty) if seat_like and qty else 0.0,
            "humans_over_seats": max(0.0, est_low - qty) if seat_like else 0.0,
            "max_concurrency_per_cred": cmax("max_concurrency"),
            "overlap_ratio": (csum("overlap_minutes") / total_min) if total_min else 0.0,
            "handoffs_per_30d": cmax("handoffs") * 30 / window_days,
            "impossible_travel": csum("impossible_travel"),
            "max_kmh": cmax("max_kmh"),
            "span_p90_max": cmax("span_p90_h"),
            "cities_7d_max": cmax("cities_7d_max"),
            "divergence_max": cmax("divergence_max"),
            "device_growth": max(0.0, csum("devices_second_half") - csum("devices_first_half")),
            "peak_concurrency": peak, "p95_daily_peak": p95,
            "peak_concurrency_ratio": (peak / qty) if model == "floating" and qty else 0.0,
            "denied_checkouts": int(denied.get(account_id, 0)),
            "denied_rate": float(denied.get(account_id, 0)) / n_sess,
            "active_nodes": active_nodes,
            "active_nodes_ratio": (active_nodes / qty) if model == "node_locked" and qty else 0.0,
            "clone_family_max": clone_family if model == "node_locked" else 0,
            "activations_per_day_max": float(act_per_day.get(account_id, 0)),
            "unentitled_calls": int(len(unent)),
            "unentitled_share": float(len(unent)) / max(1, len(f)),
            "unentitled_users": int(unent["user_ref"].nunique()) if not unent.empty else 0,
            "unentitled_features": sorted(unent["feature_code"].unique().tolist()) if not unent.empty else [],
            "checksum_fail_rate": float((~s["sdk_checksum_ok"]).mean()) if not s.empty else 0.0,
            "no_heartbeat_rate": float((long_sess["heartbeat_count"] == 0).mean()) if len(long_sess) else 0.0,
            "sig_ok_rate": float(s["sig_ok"].mean()) if not s.empty else 1.0,
            "foreign_domains": int(foreign["user_domain"].nunique()),
            "foreign_countries": int(foreign.loc[foreign["country"] != A["country"], "country"].nunique()),
            "sessions": int(len(s)), "active_days": active_days,
            "sessions_per_seat_day": len(human) / max(1, qty) / max(1, active_days),
            "share_terminal_server": float(s["is_terminal_server"].mean()) if not s.empty else 0.0,
            "share_machine": float(s["is_machine"].mean()) if not s.empty else 0.0,
            "share_vpn": float(s["is_vpn"].mean()) if not s.empty else 0.0,
            "share_hosting": float(s["is_hosting"].mean()) if not s.empty else 0.0,
            "share_corporate": float((s["asn_type"] == "corporate").mean()) if not s.empty and "asn_type" in s.columns else 0.0,
            "industry": str(A.get("industry", "")) if hasattr(A, "get") else (str(A["industry"]) if "industry" in A else ""),
            "purpose": str(L.get("purpose", "academic" if tier == "academic" else ("evaluation" if tier == "evaluation" else "commercial"))) if hasattr(L, "get") else ("academic" if tier == "academic" else "commercial"),
            "is_compliance_drift": bool(A.get("persona") == "compliance_drift") if hasattr(A, "get") else (A["persona"] == "compliance_drift" if "persona" in A else False),
            "declared_env": declared.get(account_id, []),
        }
        if not seat_like:
            # Per-login behaviour is not what floating / node-locked licences meter, so these
            # features are neutralised for those models (licence-model-aware detection).
            for k in SEAT_ONLY_FEATURES:
                row[k] = 0.0
        rows.append(row)

    df = pd.DataFrame(rows)
    df["cohort"] = df["product_id"] + "|" + df["license_model"] + "|" + df["size_band"]
    return FeatureSet(accounts=df, credentials=cred_details, sessions=sessions)
