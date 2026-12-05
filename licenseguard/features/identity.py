"""Identity resolution: estimate how many distinct people use one credential.

Devices are merged into "people" when they are never used at the same time, are not
used from far-apart cities on the same days, and show a similar feature-usage mix
(Jensen-Shannon distance). Machine sessions (headless CI runners, containers) are
not people and are excluded. The estimate is reported as a range by repeating the
clustering with a lenient (low estimate) and a strict (high estimate) merge threshold.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

MERGE_THRESHOLDS = {"low": 0.50, "mid": 0.38, "high": 0.26}
OVERLAP_MIN = 5.0            # minutes of overlap that rule out "same person"
HANDOFF_MAX_GAP_MIN = 5.0
FAR_KM = 300.0
MAX_KMH = 900.0              # faster than a commercial flight
SPAN_PER_PERSON_H = 13.5     # one person rarely works more than this per day


def js_distance(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_p = np.nansum(np.where(p > 0, p * np.log2(p / m), 0.0))
        kl_q = np.nansum(np.where(q > 0, q * np.log2(q / m), 0.0))
    return float(math.sqrt(max(0.0, 0.5 * kl_p + 0.5 * kl_q)))


def haversine_np(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


@dataclass
class CredentialStats:
    user_ref: str
    n_sessions: int
    n_human_devices: int
    machine_sessions: int
    est_low: float
    est_mid: float
    est_high: float
    max_concurrency: int
    overlap_minutes: float
    total_minutes: float
    handoffs: int
    impossible_travel: int
    max_kmh: float
    span_p90_h: float
    cities_7d_max: int
    divergence_max: float
    devices_first_half: int
    devices_second_half: int
    active_days: int
    cities: list[str]

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _mix_vectors(fu: pd.DataFrame, features: list[str]) -> dict[str, np.ndarray]:
    out = {}
    if fu.empty:
        return out
    counts = fu.groupby(["device_key", "feature_code"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=features, fill_value=0)
    for dk, row in counts.iterrows():
        v = row.to_numpy(dtype=float) + 0.5          # Laplace smoothing
        out[dk] = v / v.sum()
    return out


def _conflicts(sess: pd.DataFrame) -> set[frozenset]:
    """Device pairs that cannot be one person (simultaneous use or far apart on the same days)."""
    pairs: set[frozenset] = set()
    rows = sess[["start", "end", "device_key"]].to_numpy()
    active: list[tuple] = []
    for start, end, dk in rows:
        active = [a for a in active if a[1] > start]
        for a_start, a_end, a_dk in active:
            if a_dk != dk and (min(a_end, end) - start).total_seconds() / 60 > OVERLAP_MIN:
                pairs.add(frozenset((a_dk, dk)))
        active.append((start, end, dk))
    geo = sess[~(sess["is_vpn"] | sess["is_hosting"])]
    if geo["device_key"].nunique() > 1:
        dom = geo.groupby("device_key").agg(lat=("lat", "median"), lon=("lon", "median"))
        days = geo.groupby("device_key")["date"].apply(set)
        keys = list(dom.index)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                d = haversine_np(dom.at[a, "lat"], dom.at[a, "lon"], dom.at[b, "lat"], dom.at[b, "lon"])
                if d > FAR_KM and len(days[a] & days[b]) >= 3:
                    pairs.add(frozenset((a, b)))
    return pairs


def _cluster(devices: list[str], mix: dict[str, np.ndarray], conflicts: set[frozenset], threshold: float) -> int:
    clusters = [{d} for d in devices]
    dist = {}
    for i, a in enumerate(devices):
        for b in devices[i + 1:]:
            if a in mix and b in mix:
                dist[frozenset((a, b))] = js_distance(mix[a], mix[b])
            else:
                dist[frozenset((a, b))] = threshold  # too little data to tell them apart
    while len(clusters) > 1:
        best, best_d = None, None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                ok, worst = True, 0.0
                for a in clusters[i]:
                    for b in clusters[j]:
                        key = frozenset((a, b))
                        if key in conflicts:
                            ok = False
                            break
                        worst = max(worst, dist.get(key, 1.0))
                    if not ok:
                        break
                if ok and worst <= threshold and (best_d is None or worst < best_d):
                    best, best_d = (i, j), worst
        if best is None:
            break
        i, j = best
        clusters[i] |= clusters[j]
        clusters.pop(j)
    return len(clusters)


def credential_stats(sess: pd.DataFrame, fu: pd.DataFrame, features: list[str], window_mid) -> CredentialStats:
    user_ref = str(sess["user_ref"].iloc[0])
    machine = sess[sess["is_machine"]]
    human = sess[~sess["is_machine"]].sort_values("start")
    if human.empty:
        return CredentialStats(user_ref, len(sess), 0, len(machine), 0, 0, 0, 0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0,
                               0.0, 0, 0, int(sess["date"].nunique()), [])
    devices = sorted(human["device_key"].unique())
    fu_h = fu[fu["session_id"].isin(set(human["session_id"]))]
    if "device_key" not in fu_h.columns:
        fu_h = fu_h.merge(human[["session_id", "device_key"]], on="session_id", how="left")
    mix = _mix_vectors(fu_h, features)
    conflicts = _conflicts(human)

    est = {k: _cluster(devices, mix, conflicts, t) for k, t in MERGE_THRESHOLDS.items()}

    # concurrency sweep
    t_start = human["start"].to_numpy("datetime64[s]").astype("int64").astype(float)
    t_end = human["end"].to_numpy("datetime64[s]").astype("int64").astype(float)
    marks = np.concatenate([np.stack([t_start, np.ones(len(human))], 1),
                            np.stack([t_end, -np.ones(len(human))], 1)])
    marks = marks[np.lexsort((marks[:, 1], marks[:, 0]))]
    level, max_conc, overlap_s, last_t = 0, 0, 0.0, None
    for t, delta in marks:
        if last_t is not None and level >= 2:
            overlap_s += t - last_t
        level += int(delta)
        max_conc = max(max_conc, level)
        last_t = t
    overlap_minutes = overlap_s / 60.0

    # hand-offs: device changes with a gap of 0-5 minutes
    st = human["start"].to_numpy()
    en = human["end"].to_numpy()
    dk = human["device_key"].to_numpy()
    gaps = (st[1:] - en[:-1]) / np.timedelta64(1, "m") if len(human) > 1 else np.array([])
    handoffs = int(np.sum((dk[1:] != dk[:-1]) & (gaps >= 0) & (gaps <= HANDOFF_MAX_GAP_MIN))) if len(gaps) else 0

    # impossible travel between consecutive non-VPN sessions
    geo = human[~(human["is_vpn"] | human["is_hosting"])]
    impossible, max_kmh = 0, 0.0
    if len(geo) > 1:
        lat, lon = geo["lat"].to_numpy(float), geo["lon"].to_numpy(float)
        d_km = haversine_np(lat[:-1], lon[:-1], lat[1:], lon[1:])
        dt_h = (geo["start"].to_numpy()[1:] - geo["end"].to_numpy()[:-1]) / np.timedelta64(1, "h")
        far = d_km > FAR_KM
        speed = np.where(dt_h > 0.25, d_km / np.maximum(dt_h, 1e-6), np.inf)
        bad = far & (speed > MAX_KMH)
        impossible = int(bad.sum())
        finite = speed[far & np.isfinite(speed)]
        max_kmh = float(finite.max()) if finite.size else (99999.0 if bad.any() else 0.0)

    # daily active span (first start to last end)
    daily = human.groupby("date").agg(first=("start", "min"), last=("end", "max"))
    spans = (daily["last"] - daily["first"]).dt.total_seconds() / 3600
    span_p90 = float(np.percentile(spans, 90)) if len(spans) else 0.0
    est = {k: max(v, int(math.ceil(span_p90 / SPAN_PER_PERSON_H))) for k, v in est.items()}

    weeks = geo.assign(week=geo["start"].dt.to_period("W"))
    cities_7d = int(weeks.groupby("week")["city"].nunique().max()) if len(weeks) else 0

    div = 0.0
    keys = [d for d in devices if d in mix]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            div = max(div, js_distance(mix[keys[i]], mix[keys[j]]))

    first = human[human["start"] < window_mid]["device_key"].nunique()
    second = human[human["start"] >= window_mid]["device_key"].nunique()
    return CredentialStats(
        user_ref=user_ref, n_sessions=len(sess), n_human_devices=len(devices), machine_sessions=len(machine),
        est_low=float(est["low"]), est_mid=float(est["mid"]), est_high=float(est["high"]),
        max_concurrency=int(max_conc), overlap_minutes=float(overlap_minutes),
        total_minutes=float(human["minutes"].sum()), handoffs=handoffs, impossible_travel=impossible,
        max_kmh=max_kmh, span_p90_h=span_p90, cities_7d_max=cities_7d, divergence_max=div,
        devices_first_half=int(first), devices_second_half=int(second),
        active_days=int(human["date"].nunique()), cities=sorted(geo["city"].dropna().unique().tolist()),
    )
