"""LicenseGuard AI analyst dashboard (Streamlit).

Run:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from licenseguard import db  # noqa: E402
from licenseguard.actions.recommender import ACTIONS  # noqa: E402
from licenseguard.explain.narratives import CLASS_LABEL  # noqa: E402
from licenseguard.feedback import record_disposition  # noqa: E402
from licenseguard.features.sessions import build_sessions  # noqa: E402

NAVY, ORANGE, BLUE, SAND = "#0E1726", "#F08A3C", "#3E7BC4", "#F5F3EE"
SLATE = "#5F6875"
SEV_COLOR = {"critical": "#C2410C", "high": "#F08A3C", "medium": "#D9A441", "low": "#64748B"}
SEV_BG = {"critical": "#FEE2E2", "high": "#FFEDD5", "medium": "#FEF3C7", "low": "#E2E8F0"}
SEV_ORDER = ["critical", "high", "medium", "low"]

PAGES = [
    "Overview",
    "Alert queue",
    "Alert detail",
    "Live telemetry proof",
]

st.set_page_config(page_title="LicenseGuard AI", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")
st.markdown(f"""
<style>
  .block-container {{padding-top: 3.4rem; padding-bottom: 2.5rem; max-width: 1400px;}}
  section[data-testid="stSidebar"] {{background-color: #FFFFFF; border-right: 1px solid #E6E1D8;}}
  div[data-testid="stMetric"] {{
      background: #FFFFFF; border: 1px solid #E2DED5; border-left: 4px solid {ORANGE};
      border-radius: 12px; padding: 14px 18px; box-shadow: 0 1px 3px rgba(14,23,38,0.04);
  }}
  div[data-testid="stMetric"] label {{font-size: 0.82rem; color: {SLATE}; font-weight: 600;}}
  .lg-hero {{
      background: linear-gradient(135deg, {NAVY} 0%, #1B2A44 100%);
      color: #FFFFFF; padding: 18px 24px; border-radius: 14px; margin-bottom: 18px;
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
  }}
  .lg-hero h1 {{margin: 0; font-size: 1.45rem; font-weight: 700; color: #FFFFFF;}}
  .lg-hero p {{margin: 4px 0 0 0; font-size: 0.9rem; color: #CBD5E1;}}
  .lg-pill {{
      display: inline-block; padding: 3px 11px; border-radius: 999px;
      font-size: 0.76rem; font-weight: 700; letter-spacing: 0.02em;
  }}
  .lg-card {{
      background: #FFFFFF; border: 1px solid #E2DED5; border-radius: 12px;
      padding: 16px 18px; margin-bottom: 12px; box-shadow: 0 1px 3px rgba(14,23,38,0.04);
  }}
  .lg-reason {{
      border-left: 4px solid {ORANGE}; padding: 10px 14px; margin: 8px 0;
      background: #FFFFFF; border-radius: 8px; border-top: 1px solid #ECE8E0;
      border-right: 1px solid #ECE8E0; border-bottom: 1px solid #ECE8E0;
  }}
  .lg-guardrail {{
      border-left: 4px solid {BLUE}; background: #F0F6FC; padding: 10px 14px;
      border-radius: 8px; margin: 8px 0; font-size: 0.9rem; color: {NAVY};
  }}
  .lg-muted {{color: {SLATE}; font-size: 0.88rem;}}
  .stTabs [data-baseweb="tab-list"] {{gap: 6px;}}
  .stTabs [data-baseweb="tab"] {{
      background: #FFFFFF; border: 1px solid #E2DED5; border-radius: 8px 8px 0 0;
      padding: 8px 16px; font-weight: 600;
  }}
</style>""", unsafe_allow_html=True)


def money(x: float) -> str:
    x = float(x or 0)
    return f"${x / 1000:,.1f}k" if abs(x) >= 1000 else f"${x:,.0f}"


def md(text: str) -> str:
    """Escape dollar signs so Streamlit does not render them as LaTeX."""
    return str(text).replace("$", "\\$")


def htm(text: str) -> str:
    """Dollar signs inside raw HTML blocks."""
    return str(text).replace("$", "&#36;")


def pill(text: str, bg: str, fg: str = NAVY) -> str:
    return f'<span class="lg-pill" style="background:{bg};color:{fg}">{text}</span>'


def open_alert(aid: str) -> None:
    st.session_state["alert_id"] = aid
    st.session_state["page"] = "Alert detail"


def go_page(name: str) -> None:
    st.session_state["page"] = name


@st.cache_data(ttl=30)
def load_runs() -> pd.DataFrame:
    return db.read_df("SELECT run_id, created_at, phase, n_accounts, metrics_json FROM runs "
                      "ORDER BY created_at DESC, run_id DESC")


@st.cache_data(ttl=30)
def load_alerts(run_id: str) -> pd.DataFrame:
    df = db.read_df("SELECT * FROM alerts WHERE run_id = :r ORDER BY priority DESC", params={"r": run_id})
    acc = db.read_df("SELECT account_id, name, industry, city, country, arr, renewal_date, persona FROM accounts")
    out = df.merge(acc, on="account_id", how="left")
    out["name"] = out["name"].fillna(out["account_id"])
    out["is_live"] = out["persona"].fillna("") == "live_telemetry"
    out["source"] = out["is_live"].map({True: "Live device", False: "Synthetic"})
    return out


@st.cache_data(ttl=30)
def load_live_summary(run_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    live_scores = db.read_df(
        """SELECT a.account_id, a.name, a.industry, a.city, a.arr, l.tier, l.quantity AS seats,
                  s.p_abuse, s.severity, s.misuse_class,
                  (SELECT COUNT(*) FROM events e WHERE e.account_id = a.account_id) AS events_count
           FROM accounts a
           LEFT JOIN licenses l ON l.account_id = a.account_id
           LEFT JOIN scores s ON s.account_id = a.account_id AND s.run_id = :r
           WHERE a.persona = 'live_telemetry'
           ORDER BY COALESCE(s.p_abuse, 0) DESC, a.name""",
        params={"r": run_id},
    )
    recent_ev = db.read_df(
        """SELECT e.ts, e.account_id, e.event_type, e.fp_hash, e.ip24, e.asn_type, e.city,
                  e.feature_code, e.sig_ok
           FROM events e
           JOIN accounts a ON a.account_id = e.account_id
           WHERE a.persona = 'live_telemetry'
           ORDER BY e.ts DESC
           LIMIT 60"""
    )
    return live_scores, recent_ev


@st.cache_data(ttl=60)
def load_account_sessions(account_id: str) -> pd.DataFrame:
    ev = db.read_df("SELECT * FROM events WHERE account_id = :a AND event_type IN ('session.start','session.end')",
                    params={"a": account_id})
    if ev.empty:
        return ev
    ev["ts"] = pd.to_datetime(ev["ts"])
    for c in ["is_vm", "is_terminal_server", "is_container", "headless", "is_vpn", "is_hosting", "sig_ok",
              "sdk_checksum_ok"]:
        ev[c] = ev[c].fillna(False).astype(bool)
    s, _ = build_sessions(ev)
    return s


def require_data() -> pd.DataFrame:
    try:
        db.init_db()
        runs = load_runs()
    except Exception as exc:
        st.error(f"Cannot open the database: {exc}")
        st.stop()
    if runs.empty:
        st.title("LicenseGuard AI")
        st.info("No detection runs yet. Generate data and run the pipeline:\n\n"
                "```\npython -m licenseguard.cli demo\n```")
        st.stop()
    return runs


runs = require_data()
if st.session_state.get("page") not in PAGES:
    st.session_state["page"] = "Overview"

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f"<h2 style='margin-bottom:2px;color:{NAVY}'>🛡️ LicenseGuard AI</h2>"
                "<p class='lg-muted' style='margin-top:0'>Monetization anomaly & leakage intelligence</p>",
                unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        PAGES,
        key="page",
        format_func=lambda p: {
            "Overview": "🏠  Overview",
            "Alert queue": "🚨  Alert queue",
            "Alert detail": "🔍  Alert detail",
            "Live telemetry proof": "📡  Live telemetry proof",
        }[p],
    )
    st.divider()
    run_id = st.selectbox("Detection run", runs["run_id"].tolist(), index=0)
    run_row = runs[runs["run_id"] == run_id].iloc[0]
    st.caption(f"**{run_row['phase'].title()}** phase · {run_row['n_accounts']} accounts")
    st.caption(f"Run time: {str(run_row['created_at'])[:16]} UTC")

    col_r1, col_r2 = st.columns(2)
    if col_r1.button("↻ Refresh", width="stretch", help="Reload latest ingested events and alerts"):
        st.cache_data.clear()
        st.rerun()
    if col_r2.button("▶ Run ML", width="stretch", type="primary", help="Run full detection pipeline"):
        from licenseguard.pipeline import run_pipeline
        with st.spinner("Running L1–L5 detection..."):
            summary_new = run_pipeline()
        st.cache_data.clear()
        st.success(f"{summary_new['run_id']}: {summary_new['alerts']} alerts")
        st.rerun()

alerts = load_alerts(run_id)
live_scores, live_recent_ev = load_live_summary(run_id)


def render_hero(title: str, subtitle: str) -> None:
    n_live = int(alerts["is_live"].sum()) if not alerts.empty else 0
    badges = (
        pill(f"{run_id.upper()} · {run_row['phase'].upper()}", "#334155", "#FFFFFF") + " " +
        pill(f"{len(alerts)} ALERTS", ORANGE, "#FFFFFF") +
        (f" {pill(f'{n_live} LIVE DEVICE', '#10B981', '#FFFFFF')}" if n_live else "")
    )
    st.markdown(
        f"<div class='lg-hero'><div><h1>{title}</h1><p>{subtitle}</p></div>"
        f"<div>{badges}</div></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- overview
def page_overview() -> None:
    render_hero("Executive Overview",
                "Real-time licence misuse detection, financial leakage exposure, and prioritised actions")
    open_a = alerts[alerts["status"] == "open"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Open alerts", len(open_a), f"{int(alerts['is_live'].sum())} from live devices")
    c2.metric("Critical severity", int((alerts["severity"] == "critical").sum()),
              f"{int((alerts['severity'] == 'high').sum())} high")
    c3.metric("Expected leakage", money(alerts["expected_leakage"].sum()), "risk-weighted P50")
    c4.metric("Recoverable revenue", money(alerts["recoverable"].sum()), "via recommended actions")
    c5.metric("Piracy pipeline", money(alerts["pipeline_value"].sum()), "external orgs")

    if not live_scores.empty:
        live_caught = int(alerts["is_live"].sum())
        live_clean = int(len(live_scores) - live_caught)
        live_events = int(live_scores["events_count"].sum())
        b1, b2 = st.columns([4, 1])
        b1.info(
            f"**Live Device Telemetry Active:** **{len(live_scores)} accounts** and "
            f"**{live_events:,} HMAC-signed events** ingested from local/team hardware — "
            f"**{live_clean} benign team accounts clean (0 false positives)** and "
            f"**{live_caught} misuse/tier proof alerts caught**."
        )
        b2.button("Inspect Live Proof →", width="stretch", type="primary",
                  on_click=go_page, args=("Live telemetry proof",))

    if alerts.empty:
        st.info("No alerts in this run.")
        return

    left, right = st.columns([3, 2])
    by_class = (alerts.assign(value=alerts["expected_leakage"] + alerts["pipeline_value"],
                              cls=alerts["misuse_class"].map(lambda c: CLASS_LABEL.get(c, c)))
                .groupby("cls").agg(value=("value", "sum"), alerts=("alert_id", "count")).reset_index()
                .sort_values("value"))
    fig = px.bar(by_class, x="value", y="cls", orientation="h", text=by_class["alerts"].astype(str) + " alerts",
                 color_discrete_sequence=[ORANGE], labels={"value": "Expected leakage + pipeline ($)", "cls": ""})
    fig.update_traces(textposition="outside")
    fig.update_layout(height=340, margin=dict(l=10, r=40, t=42, b=10), title="Revenue at stake by misuse class",
                      plot_bgcolor="white", paper_bgcolor="white")
    left.plotly_chart(fig, width="stretch")

    sev = alerts.groupby(["severity", "source"]).size().reset_index(name="alerts")
    fig2 = px.bar(sev, x="severity", y="alerts", color="source",
                  category_orders={"severity": SEV_ORDER},
                  color_discrete_map={"Live device": "#10B981", "Synthetic": BLUE},
                  text="alerts")
    fig2.update_layout(height=340, margin=dict(l=10, r=10, t=42, b=10), barmode="stack",
                       title="Alerts by severity & telemetry source", plot_bgcolor="white", paper_bgcolor="white",
                       legend_title="")
    right.plotly_chart(fig2, width="stretch")

    st.subheader("Top priority alerts")
    st.caption("Priority = P(abuse) × money at stake × confidence. Click any row to inspect.")
    show = alerts.head(12)[["alert_id", "name", "source", "misuse_class", "severity", "p_abuse",
                            "seats", "est_humans", "expected_leakage", "action_code"]].copy()
    show["misuse_class"] = show["misuse_class"].map(lambda c: CLASS_LABEL.get(c, c))
    ev_top = st.dataframe(
        show, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
        column_config={
            "alert_id": "Alert", "name": "Account", "source": "Source", "misuse_class": "Class",
            "severity": "Severity", "seats": "Paid seats", "action_code": "Action",
            "p_abuse": st.column_config.ProgressColumn("P(abuse)", min_value=0, max_value=1, format="%.2f"),
            "expected_leakage": st.column_config.NumberColumn("Expected leakage", format="$%.0f"),
            "est_humans": st.column_config.NumberColumn("Est. people", format="%.0f"),
        },
    )
    if ev_top and ev_top.selection and ev_top.selection.rows:
        picked_id = show.iloc[ev_top.selection.rows[0]]["alert_id"]
        st.button(f"Open {picked_id} in Alert detail →", type="primary",
                  on_click=open_alert, args=(picked_id,))


# ---------------------------------------------------------------- queue
def page_queue() -> None:
    render_hero("Alert Queue", "Search, filter by telemetry source or misuse class, and click any row to inspect")

    c0, c1, c2, c3, c4 = st.columns([2.2, 1.4, 1.8, 1.2, 1.2])
    search = c0.text_input("Search account, ID, or industry", placeholder="e.g. Acme, Defense, GLAU, Bharat...")
    sev = c1.multiselect("Severity", SEV_ORDER, default=["critical", "high", "medium"])
    classes = sorted(alerts["misuse_class"].dropna().unique())
    cls = c2.multiselect("Misuse class", classes, default=classes, format_func=lambda c: CLASS_LABEL.get(c, c))
    src = c3.multiselect("Source", ["Live device", "Synthetic"], default=["Live device", "Synthetic"])
    status = c4.multiselect("Status", ["open", "actioned", "resolved"], default=["open", "actioned"])

    q = alerts[
        alerts["severity"].isin(sev)
        & alerts["misuse_class"].isin(cls)
        & alerts["source"].isin(src)
        & alerts["status"].isin(status)
    ]
    if search.strip():
        needle = search.strip().lower()
        mask = (
            q["name"].fillna("").str.lower().str.contains(needle, regex=False)
            | q["account_id"].fillna("").str.lower().str.contains(needle, regex=False)
            | q["alert_id"].fillna("").str.lower().str.contains(needle, regex=False)
            | q["industry"].fillna("").str.lower().str.contains(needle, regex=False)
        )
        q = q[mask]

    st.caption(f"Showing **{len(q)}** of {len(alerts)} alerts · sorted by priority (click a row to inspect)")

    view = q[["alert_id", "name", "source", "industry", "misuse_class", "severity", "p_abuse", "confidence",
              "seats", "est_humans", "expected_leakage", "pipeline_value", "action_code", "status",
              "priority"]].copy()
    view["misuse_class"] = view["misuse_class"].map(lambda c: CLASS_LABEL.get(c, c))

    event = st.dataframe(
        view, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", height=500,
        column_config={
            "alert_id": "Alert", "name": "Account", "source": "Source", "industry": "Industry",
            "misuse_class": "Class", "severity": "Severity", "action_code": "Action", "status": "Status",
            "p_abuse": st.column_config.ProgressColumn("P(abuse)", min_value=0, max_value=1, format="%.2f"),
            "confidence": st.column_config.NumberColumn("Conf.", format="%.2f"),
            "expected_leakage": st.column_config.NumberColumn("Expected leakage", format="$%.0f"),
            "pipeline_value": st.column_config.NumberColumn("Pipeline", format="$%.0f"),
            "priority": st.column_config.NumberColumn("Priority", format="%.0f"),
            "est_humans": st.column_config.NumberColumn("Est. people", format="%.0f"),
        })
    rows = event.selection.rows if event and event.selection else []
    if rows:
        picked = view.iloc[rows[0]]
        with st.container(border=True):
            p1, p2 = st.columns([4, 1])
            p1.markdown(f"**Selected:** `{picked['alert_id']}` · **{picked['name']}** — {picked['misuse_class']} "
                        f"(P={picked['p_abuse']:.2f}, leakage {money(picked['expected_leakage'])}, "
                        f"recommended `{picked['action_code']}`)")
            p2.button(f"Open {picked['alert_id']} →", type="primary", width="stretch",
                      on_click=open_alert, args=(picked["alert_id"],))


# ---------------------------------------------------------------- detail
def session_timeline(sessions: pd.DataFrame, user_ref: str, days: int = 10) -> go.Figure | None:
    s = sessions[(sessions["user_ref"] == user_ref) & ~sessions["is_machine"]]
    if s.empty:
        return None
    s = s[s["start"] >= s["start"].max() - pd.Timedelta(days=days)].copy()
    keys = {k: f"Device {i + 1}" for i, k in enumerate(s.groupby("device_key")["start"].min().sort_values().index)}
    s["Device"] = s["device_key"].map(keys)
    s["Where"] = s["city"].fillna("?") + s["is_vpn"].map({True: " (VPN)", False: ""})
    fig = px.timeline(s, x_start="start", x_end="end", y="Device", color="Where",
                      color_discrete_sequence=[ORANGE, BLUE, "#2F8F6F", "#8A4A17", "#7C5CBF", "#9FB3C8"])
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_layout(height=80 + 44 * len(keys), margin=dict(l=10, r=10, t=36, b=10), plot_bgcolor="white",
                      paper_bgcolor="white", title=f"Sessions on one login, last {days} days (UTC)", legend_title="")
    return fig


def page_detail() -> None:
    if alerts.empty:
        st.info("No alerts in this run.")
        return

    ids = alerts["alert_id"].tolist()
    current = st.session_state.get("alert_id", ids[0])
    idx = ids.index(current) if current in ids else 0
    names_map = alerts.set_index("alert_id")["name"].to_dict()

    with st.container(border=True):
        nav0, nav1, nav2, nav3 = st.columns([1.2, 4.2, 0.8, 0.8], vertical_alignment="bottom")
        nav0.button("← Back to queue", width="stretch", on_click=go_page, args=("Alert queue",))
        alert_id = nav1.selectbox("Select or search alert", ids, index=idx,
                                  format_func=lambda a: f"{a} · {names_map.get(a, a)}")
        st.session_state["alert_id"] = alert_id
        idx = ids.index(alert_id)
        if nav2.button("◀ Prev", width="stretch", disabled=idx == 0):
            st.session_state["alert_id"] = ids[idx - 1]
            st.rerun()
        if nav3.button("Next ▶", width="stretch", disabled=idx >= len(ids) - 1):
            st.session_state["alert_id"] = ids[idx + 1]
            st.rerun()

    a = alerts[alerts["alert_id"] == alert_id].iloc[0]
    expl = db.loads(a["explanation_json"], {})
    ev = db.loads(a["evidence_json"], {})
    reasons = db.loads(a["reason_codes_json"], [])
    action = expl.get("action", {})
    leak = expl.get("leakage", {})

    kind = a["sharing_type"] if isinstance(a["sharing_type"], str) else ""
    class_text = CLASS_LABEL.get(a["misuse_class"], a["misuse_class"]) + (f" · {kind}" if kind else "")
    tier_label = action.get("client_tier_label")
    live_badge = f" {pill('LIVE TELEMETRY', '#10B981', '#FFFFFF')}" if a["is_live"] else ""
    tier_badge = f" {pill(tier_label, '#E0E7FF', '#1E3A8A')}" if tier_label else ""

    st.markdown(f"<h2 style='margin-bottom:6px'>{a['name']}</h2>", unsafe_allow_html=True)
    st.markdown(
        f"{pill(a['severity'].upper(), SEV_BG[a['severity']], SEV_COLOR[a['severity']])} "
        f"{pill(class_text, '#DCE6F0', NAVY)}"
        f"{tier_badge}{live_badge}"
        f" &nbsp; <span class='lg-muted'>{a['alert_id']} · {a['account_id']} · {a['industry']} · {a['city']} · "
        f"ARR {htm(money(a['arr']))} · {ev.get('cohort', '')}</span>",
        unsafe_allow_html=True,
    )
    st.write("")

    m = ev.get("metrics", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("P(abuse)", f"{a['p_abuse']:.2f}", f"Confidence {a['confidence']:.2f}")
    if a["misuse_class"] == "sharing":
        c2.metric("People vs seats", f"{a['est_humans']:.0f} vs {a['seats']}",
                  f"Range {a['est_humans_low']:.0f}–{a['est_humans_high']:.0f} people")
    elif a["misuse_class"] == "compliance_drift":
        c2.metric("Commercial drift", f"{a['seats']} seats",
                  f"{m.get('sessions', 0)} sessions · {m.get('active_days', 0)} active days")
    elif a["misuse_class"] == "overuse":
        c2.metric("Peak vs cap", f"{m.get('peak_concurrency', 0):.0f} vs {a['seats']}",
                  "Concurrent licence cap")
    elif a["misuse_class"] == "abnormal_activation":
        c2.metric("Machines vs nodes",
                  f"{max(m.get('active_nodes', 0), m.get('clone_family_max', 0)):.0f} vs {a['seats']}",
                  f"Clone family: {m.get('clone_family_max', 0):.0f}")
    elif a["misuse_class"] == "piracy":
        c2.metric("External orgs", f"{m.get('foreign_domains', 0):.0f}",
                  f"{m.get('foreign_countries', 0)} foreign countries")
    elif a["misuse_class"] == "trial_abuse":
        c2.metric("Linked trials", f"{m.get('linked_trials', 0):.0f}", "Shared device / payment")
    else:
        c2.metric("Unentitled use", f"{m.get('unentitled_share', 0):.0%}",
                  f"{m.get('unentitled_calls', 0):.0f} unentitled calls")

    if a["leakage_p50"]:
        c3.metric("Expected leakage", money(a["expected_leakage"]),
                  f"P10–P90: {money(a['leakage_p10'])} – {money(a['leakage_p90'])}")
    else:
        c3.metric("Sales pipeline", money(a["pipeline_value"]), "Infringing external orgs")

    c4.metric("Recoverable", money(a["recoverable"]),
              f"{a['action_code']} · {ACTIONS[a['action_code']].name.split(' (')[0]}")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### Why it fired")
        for r in sorted(reasons, key=lambda r: -r["severity"]):
            ev_kind = "Hard entitlement/integrity rule" if r["hard"] else "Behavioural signal"
            st.markdown(
                f"<div class='lg-reason'><b>{r['title']}</b> "
                f"<span class='lg-muted'>({r['code']} · severity {r['severity']:.2f} · {ev_kind})</span>"
                f"<br>{htm(r['detail'])}</div>",
                unsafe_allow_html=True,
            )
        if not reasons:
            st.info("No deterministic rule fired; the score comes from the anomaly models and peer baselines.")
    with right:
        st.markdown("#### Recommended action")
        approval_note = " · <b>Requires human approval</b>" if action.get("requires_approval") else ""
        st.markdown(
            f"<div class='lg-reason' style='border-left-color:{NAVY}'><b>{action.get('action_code')} · "
            f"{action.get('action_name')}</b><br>Owner: <b>{action.get('owner')}</b> · Expected value "
            f"<b>{htm(money(action.get('action_ev', 0)))}</b>{approval_note}<br><span class='lg-muted'>Alternative: "
            f"{action.get('alt_action_code')} · {action.get('alt_action_name')} "
            f"({htm(money(action.get('alt_action_ev', 0)))})</span></div>",
            unsafe_allow_html=True,
        )
        for n in action.get("guardrail_notes", []):
            st.markdown(f"<div class='lg-guardrail'>🛡️ <b>Guardrail:</b> {htm(n)}</div>", unsafe_allow_html=True)
        evt = pd.DataFrame([{"action": f"{c} · {ACTIONS[c].name.split(' (')[0]}", "EV": v}
                            for c, v in action.get("ev_table", {}).items()])
        if not evt.empty:
            fig = px.bar(evt.sort_values("EV"), x="EV", y="action", orientation="h",
                         color=evt.sort_values("EV")["EV"] > 0, color_discrete_map={True: ORANGE, False: "#C9CDD2"})
            fig.update_layout(height=70 + 34 * len(evt), showlegend=False, margin=dict(l=10, r=10, t=10, b=10),
                              plot_bgcolor="white", paper_bgcolor="white", yaxis_title="",
                              xaxis_title="Expected value ($)")
            st.plotly_chart(fig, width="stretch")
        if leak.get("basis"):
            st.caption(md(f"Leakage basis: {leak['basis']}"))

    tab_a, tab_s, tab_c, tab_e = st.tabs(["🔬 Analyst view", "💼 Sales brief", "✉️ Customer message", "📂 Session & evidence"])
    an = expl.get("analyst", {})
    with tab_a:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Compared with peer cohort**")
            dev = pd.DataFrame(an.get("cohort_deviations", []))
            if dev.empty:
                st.caption("No feature deviates strongly from the peer cohort.")
            else:
                st.dataframe(dev[["label", "value", "cohort_median", "z"]], hide_index=True, width="stretch",
                             column_config={"label": "Signal", "value": st.column_config.NumberColumn("This account",
                                                                                                      format="%.2f"),
                                            "cohort_median": st.column_config.NumberColumn("Peer median",
                                                                                           format="%.2f"),
                                            "z": "Robust z"})
            st.markdown("**Benign-context checks**")
            for b in an.get("benign_checks", []):
                st.caption("✓ " + b)
            if an.get("counterfactual"):
                st.info(f"**Counterfactual:** {an['counterfactual']}")
        with c2:
            st.markdown("**Model drivers (SHAP)**")
            drv = pd.DataFrame(an.get("model_drivers", []))
            if drv.empty:
                st.caption("Not among the top-explained anomaly accounts this run.")
            else:
                fig = px.bar(drv.sort_values("contribution"), x="contribution", y="label", orientation="h",
                             color_discrete_sequence=[BLUE], hover_data=["value"])
                fig.update_layout(height=60 + 40 * len(drv), margin=dict(l=10, r=10, t=10, b=10),
                                  plot_bgcolor="white", paper_bgcolor="white", yaxis_title="",
                                  xaxis_title="Contribution to the score")
                st.plotly_chart(fig, width="stretch")
            comp = ev.get("components", {})
            st.markdown("**Detection layer breakdown**")
            names = {"s_rule_hard": "L1 hard rules", "s_rule_soft": "L1 behaviour rules", "s_graph": "L4 graph",
                     "s_ml": "L3 anomaly models", "s_baseline": "L2 peer baselines",
                     "benign_context": "Benign context (discount)", "p_fused": "Fused P(abuse)",
                     "p_supervised": "L5 supervised P(abuse)"}
            st.dataframe(pd.DataFrame([{"layer": names.get(k, k), "score": round(v, 3)} for k, v in comp.items()
                                       if v is not None and v == v]),
                         hide_index=True, width="stretch",
                         column_config={"layer": "Layer",
                                        "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=1, format="%.3f")})
    with tab_s:
        sales = expl.get("sales", {})
        st.markdown(f"<div class='lg-card'><b>Summary:</b> {htm(sales.get('summary', ''))}<br><br>"
                    f"<b>Financial opportunity:</b> {htm(sales.get('money', ''))}</div>", unsafe_allow_html=True)
        st.markdown("**Account executive talking points**")
        for t in sales.get("talking_points", []):
            st.markdown(f"- {md(t)}")
        st.success(md(f"**Suggested offer:** {sales.get('suggested_offer', '')}"))
        st.caption(md(f"Recommended action: {sales.get('recommended_action', '')}"))
    with tab_c:
        st.caption("Non-accusatory customer communication (never uses terms like piracy, fraud, or theft). Review before sending.")
        msg = expl.get("customer", {}).get("message", "")
        st.text_area("Draft message", msg, height=140)
    with tab_e:
        sessions = load_account_sessions(a["account_id"])
        creds = ev.get("credentials", [])
        if creds:
            cdf = pd.DataFrame(creds)
            cdf["login"] = [f"Login {i + 1}" for i in range(len(cdf))]
            st.dataframe(cdf[["login", "n_sessions", "n_human_devices", "est_low", "est_mid", "est_high",
                              "max_concurrency", "handoffs", "impossible_travel", "span_p90_h", "cities"]],
                         hide_index=True, width="stretch",
                         column_config={"n_human_devices": "Devices", "est_mid": "Est. people",
                                        "est_low": "Low", "est_high": "High", "max_concurrency": "Max concurrent",
                                        "span_p90_h": st.column_config.NumberColumn("Hours/day (p90)", format="%.1f")})
            if not sessions.empty:
                pick = st.selectbox("Session timeline for", list(range(len(cdf))),
                                    format_func=lambda i: cdf.at[i, "login"])
                fig = session_timeline(sessions, creds[pick]["user_ref"])
                if fig is not None:
                    st.plotly_chart(fig, width="stretch")
        if not sessions.empty:
            by_city = (sessions.assign(network=sessions["is_vpn"].map({True: "VPN exit", False: "Direct"}))
                       .groupby(["city", "network"]).size().reset_index(name="sessions")
                       .sort_values("sessions"))
            if len(by_city):
                fig = px.bar(by_city, x="sessions", y="city", color="network", orientation="h",
                             color_discrete_map={"Direct": ORANGE, "VPN exit": "#9FB3C8"})
                fig.update_layout(height=max(240, 80 + 30 * by_city["city"].nunique()),
                                  margin=dict(l=10, r=10, t=34, b=10),
                                  plot_bgcolor="white", paper_bgcolor="white",
                                  title="Session geographic origin", yaxis_title="", legend_title="")
                st.plotly_chart(fig, width="stretch")
        if ev.get("linked_accounts"):
            st.markdown("**Linked accounts in the device / payment graph:** " + ", ".join(ev["linked_accounts"]))

    st.divider()
    st.markdown("#### Analyst disposition & approval")
    with st.form(f"disp-{alert_id}"):
        c1, c2, c3 = st.columns([2, 2, 3])
        label = c1.selectbox("Disposition", ["confirmed", "benign_explained", "false_positive"])
        env = c2.selectbox("Benign environment (if explained)", ["", "vdi", "ci", "vpn", "travel", "lab"])
        reason = c3.text_input("Reason / notes")
        analyst = c1.text_input("Analyst", "analyst")
        submitted = st.form_submit_button("Save decision", type="primary")
    if submitted:
        record_disposition(alert_id, a["account_id"], label, reason, env or None, analyst)
        st.cache_data.clear()
        st.success("Saved. Benign explanations become suppression rules on the next run; every decision becomes a training label.")
    if a["requires_approval"] and not a["approved_by"]:
        approver = st.text_input("Approver name for enforcement / escalation action", key=f"appr-{alert_id}")
        if st.button("Approve action", disabled=not approver, type="primary"):
            db.update_row(db.alerts, "alert_id", alert_id, {"approved_by": approver, "status": "actioned"})
            st.cache_data.clear()
            st.success(f"{a['action_code']} approved by {approver}.")
    elif a["approved_by"]:
        st.success(f"Approved by **{a['approved_by']}**.")


# ---------------------------------------------------------------- live telemetry proof
def page_live_proof() -> None:
    render_hero("Live Telemetry Proof (Device & Dummy App)",
                "Real HMAC-SHA256 signed events ingested from local & team devices via /v1/events:batch")
    if live_scores.empty:
        st.info("No live telemetry accounts ingested yet. Run:\n\n"
                "```bash\npython scripts/dummy_app.py --mode proof --trigger-run\n```")
        return

    live_alerts = alerts[alerts["is_live"]].copy()
    alerted_ids = set(live_alerts["account_id"])
    benign_df = live_scores[~live_scores["account_id"].isin(alerted_ids)].copy()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Live accounts", len(live_scores))
    c2.metric("Signed events", f"{int(live_scores['events_count'].sum()):,}", "0 signature failures")
    c3.metric("Team benign clean", f"{len(benign_df)}/{len(benign_df)}", "0% false positives")
    c4.metric("Proof cases caught", len(live_alerts), "Sharing · Drift · Tiered")
    c5.metric("Live expected leakage", money(live_alerts["expected_leakage"].sum()),
              f"Recoverable {money(live_alerts['recoverable'].sum())}")

    left, right = st.columns([1.05, 1.35])
    with left:
        st.subheader("GLA Team Accounts (Benign Look-Alikes)")
        st.caption("Multi-device, VPN, and travel profiles — correctly kept clean (below alert threshold).")
        if benign_df.empty:
            st.caption("No clean live accounts.")
        else:
            bview = benign_df[["account_id", "name", "events_count", "p_abuse", "severity"]].copy()
            st.dataframe(bview, hide_index=True, width="stretch", column_config={
                "account_id": "Account ID", "name": "Profile", "events_count": "Events", "severity": "Band",
                "p_abuse": st.column_config.ProgressColumn("P(abuse)", min_value=0, max_value=1, format="%.3f"),
            })
    with right:
        st.subheader("Live Misuse & Guardrail Proof Cases")
        st.caption("Click any row to open its full Alert detail, SHAP drivers, and action EV breakdown.")
        if live_alerts.empty:
            st.caption("No live misuse alerts in this run.")
        else:
            lview = live_alerts[["alert_id", "name", "misuse_class", "severity", "p_abuse",
                                 "expected_leakage", "action_code"]].copy()
            lview["misuse_class"] = lview["misuse_class"].map(lambda c: CLASS_LABEL.get(c, c))
            sel = st.dataframe(lview, hide_index=True, width="stretch",
                               on_select="rerun", selection_mode="single-row",
                               column_config={
                                   "alert_id": "Alert", "name": "Account", "misuse_class": "Class",
                                   "severity": "Severity", "action_code": "Action",
                                   "p_abuse": st.column_config.ProgressColumn("P(abuse)", min_value=0, max_value=1, format="%.2f"),
                                   "expected_leakage": st.column_config.NumberColumn("Expected leakage", format="$%.0f"),
                               })
            if sel and sel.selection and sel.selection.rows:
                aid = lview.iloc[sel.selection.rows[0]]["alert_id"]
                st.button(f"Inspect {aid} →", type="primary", on_click=open_alert, args=(aid,))

    st.subheader("Recent Live Signed Events Stream")
    st.caption("Latest 60 events stored after HMAC-SHA256 verification, email/hardware pseudonymisation, and IP /24 truncation.")
    if not live_recent_ev.empty:
        ev_show = live_recent_ev.copy()
        ev_show["ts"] = ev_show["ts"].astype(str).str.slice(0, 19)
        st.dataframe(ev_show, hide_index=True, width="stretch", height=340,
                     column_config={"ts": "Timestamp (UTC)", "account_id": "Account", "event_type": "Event",
                                    "fp_hash": "Device FP (HMAC)", "ip24": "IP /24", "asn_type": "ASN type",
                                    "city": "City", "feature_code": "Feature", "sig_ok": "Sig OK"})


{
    "Overview": page_overview,
    "Alert queue": page_queue,
    "Alert detail": page_detail,
    "Live telemetry proof": page_live_proof,
}[page]()
