"""Streamlit dashboard.  Run:  streamlit run app/dashboard.py
Sign in with your tenant API key (or set DASHBOARD_API_KEY for a single-company local install)."""
from __future__ import annotations

import os
import re
import secrets
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.agent.tools import AnalystTools
from src.analysis.insights import Insights
from src.api.main import build_agent
from src.config import Settings
from src.database.repository import Repository, count_tenants, create_schema, create_tenant, make_engine, tenant_from_api_key
from src.materials.insights import MaterialsInsights
from src.materials.service import MaterialsService
from src.analysis.plan_analysis import TOLERANCE
from src.analysis.rofo_review import alerts as review_alerts, review_month, segment_totals
from src.pipeline.service import ForecastService, UploadError

st.set_page_config(page_title="Sales Forecasting Agent", page_icon="📈", layout="wide")
TOLERANCE_SOP = 0.20
SEG_COLORS = {"EV": "#2a78d6", "IPS": "#eb6834", "Solar": "#1baf7a"}
C = {"actual": "#0b0b0b", "forecast": "#2a78d6", "band": "rgba(42,120,214,0.15)", "plan": "#eb6834", "backtest": "#1baf7a", "live": "#6250d6",
     "EV": "#2a78d6", "IPS": "#eb6834", "Solar": "#1baf7a", "high": "#e34948", "medium": "#eda100", "low": "#52514e"}
PAGES = ["Executive Overview", "Forecast", "Actual vs Forecast", "Plan vs Sales", "S&OP Review", "Forecast Accuracy", "Model Performance", "SKU Intelligence",
         "Alerts & Overrides", "Raw Materials", "Data & Updates", "AI Analyst"]


@st.cache_resource
def _engine():
    e = make_engine(Settings().database_url); create_schema(e)
    return e


def fig_layout(fig, title, h=380, ytitle="units"):
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=15)), height=h, margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"), plot_bgcolor="rgba(0,0,0,0)",
                      yaxis=dict(title=ytitle, gridcolor="rgba(128,128,128,0.2)"), xaxis=dict(gridcolor="rgba(128,128,128,0.1)"))
    return fig


def pct(x, sign=True):
    return "n/a" if x is None or pd.isna(x) else (f"{x:+.1%}" if sign else f"{x:.1%}")


def num(x):
    return "n/a" if x is None or pd.isna(x) else f"{x:,.0f}"


# ------------------------------------------------------------------------------- sign in
st.sidebar.title("📈 Sales Forecasting Agent")
key = os.getenv("DASHBOARD_API_KEY") or st.sidebar.text_input("API key", type="password", key="api_key")

# Admin: the admin key (ADMIN_API_KEY) creates companies. Each company then signs in with its own key.
ADMIN_KEY = os.getenv("ADMIN_API_KEY", "")
if ADMIN_KEY and key == ADMIN_KEY:
    st.title("Admin: create a company")
    st.caption("Each company gets its own data and its own API key. The key is shown once: send it to that company.")
    with st.form("new_company"):
        tid = st.text_input("Company ID (letters, digits, - or _)", placeholder="acme")
        cname = st.text_input("Company name", placeholder="Acme Batteries")
        go = st.form_submit_button("Create company", type="primary")
    if go:
        if not tid.strip() or not cname.strip():
            st.error("Enter both a company ID and a company name.")
        else:
            try:
                new_key = create_tenant(_engine(), tid.strip(), cname.strip())
                st.success(f"Company '{tid.strip()}' created. Send this key to them; they sign in at this dashboard and upload their history.")
                st.code(new_key)
            except ValueError as exc:
                st.error(str(exc))
    st.stop()

tenant = tenant_from_api_key(_engine(), key)
if not tenant:
    st.title("Sales Forecasting Agent")
    st.info("Enter your API key in the sidebar to sign in." if not key else "Invalid API key.")
    if os.getenv("SIGNUP_ENABLED", "1") != "0":
        st.markdown("### New company? Create your account")
        st.caption("Enter your company name. You get a private workspace and a key. Sign in with the key, then upload your sales history. "
                   "The key is shown once, so save it.")
        if st.session_state.get("signups", 0) >= 3:
            st.warning("Too many sign-ups in this browser session. Try again later or contact the administrator.")
        else:
            with st.form("signup"):
                cname = st.text_input("Company name", placeholder="Acme Batteries", max_chars=60)
                go_signup = st.form_submit_button("Create my company", type="primary")
            if go_signup:
                cname = cname.strip()
                limit = int(os.getenv("MAX_COMPANIES", "200"))
                if len(cname) < 2:
                    st.error("Enter a company name of at least 2 characters.")
                elif count_tenants(_engine()) >= limit:
                    st.error("The company limit has been reached. Please contact the administrator.")
                else:
                    slug = re.sub(r"[^a-z0-9]+", "-", cname.lower()).strip("-")[:30] or "company"
                    tid = f"{slug}-{secrets.token_hex(2)}"
                    try:
                        new_key = create_tenant(_engine(), tid, cname)
                        st.session_state["signups"] = st.session_state.get("signups", 0) + 1
                        st.success(f"Company created: {cname}. Save this key now. It is shown only once.")
                        st.code(new_key)
                        st.info("Paste this key in the sidebar to sign in. You will then see the Welcome screen to upload your sales history.")
                    except ValueError as exc:
                        st.error(str(exc))
    st.stop()
repo = Repository(_engine(), tenant); settings = Settings(); I = Insights(repo, settings); T = AnalystTools(I)
st.sidebar.caption(f"Company: **{tenant}**")
page = st.sidebar.radio("Page", PAGES, label_visibility="collapsed")

if I.last_month is None:
    st.title("Welcome")
    st.write("No data yet. Upload your historical sales file (Sales sheet: Month, Code, SKU, AH, SEGMENT, sales; optional S&OP, ROFO1-3, Production; optional Keep sheet).")
    f = st.file_uploader("Historical sales file", type=["xlsx", "xls", "csv"])
    if f and st.button("Build forecast", type="primary"):
        tmp = Path(tempfile.mkdtemp()) / f.name; tmp.write_bytes(f.getvalue())
        with st.spinner("Validating, backtesting every model, selecting champions and forecasting (about 30-60 seconds)..."):
            try:
                out = ForecastService(repo, settings).build(tmp, f.name); st.success(f"Done: {out['run']['skus']} SKUs forecast."); st.rerun()
            except UploadError as exc:
                st.error(str(exc))
    st.stop()

sku_opts = I.products.assign(label=lambda d: d.sku + " | " + d.product_name.fillna("")).sort_values("label")
label_to_sku = dict(zip(sku_opts.label, sku_opts.sku))


def sku_picker(key_):
    default = I.actuals.groupby("sku").sales_quantity.sum().idxmax()
    labels = list(label_to_sku); idx = labels.index(next(l for l in labels if label_to_sku[l] == default))
    return label_to_sku[st.selectbox("SKU", labels, index=idx, key=key_)]


# ------------------------------------------------------------------------------- pages
VERDICT_STYLE = {"OVER-FORECAST": "color:#e34948;font-weight:600", "UNDER-FORECAST": "color:#2a78d6;font-weight:600",
                 "ON TARGET": "color:#1baf7a;font-weight:600", "PLAN ABOVE CURRENT": "color:#e34948;font-weight:600",
                 "PLAN BELOW CURRENT": "color:#2a78d6;font-weight:600", "IN LINE WITH CURRENT": "color:#1baf7a;font-weight:600"}


def plan_filters(prefix):
    """Sidebar filters: segment, SKU and month range. Returns (sku list, first month, last month)."""
    st.sidebar.markdown("**Filters**")
    segs = sorted(I.products.category.dropna().unique().tolist())
    seg_sel = st.sidebar.multiselect("Segment", segs, default=segs, key=f"{prefix}_seg")
    prods = I.products[I.products.category.isin(seg_sel)]
    labels = sorted(prods.sku + " | " + prods.product_name.fillna(""))
    sku_sel = st.sidebar.multiselect("SKU", labels, default=labels, key=f"{prefix}_sku")
    months = sorted(set(pd.to_datetime(I.actuals.month).dt.to_period("M").dt.to_timestamp())
                    | set(pd.to_datetime(repo.plans().month).dt.to_period("M").dt.to_timestamp()))
    lo, hi = st.sidebar.select_slider("Months", options=list(range(len(months))), value=(0, len(months) - 1),
                                      format_func=lambda i: months[i].strftime("%b %Y"), key=f"{prefix}_months")
    return [label_to_sku[x] for x in sku_sel], months[lo], months[hi]


def dev_table(m, plan_name):
    """Month by month: sales, plan, deviation (plan - sales) and verdict, coloured by verdict."""
    d = pd.DataFrame({"Month": m.month.dt.strftime("%b %Y"), "Sales": m.sales, plan_name: m.plan,
                      "Deviation (plan − sales)": m.deviation, "Deviation %": m.deviation_pct, "Verdict": m.direction})
    fmt = {"Sales": "{:,.0f}", plan_name: "{:,.0f}", "Deviation (plan − sales)": "{:+,.0f}", "Deviation %": "{:+.1%}"}
    sty = d.style.format(fmt, na_rep="n/a")
    return (sty.map if hasattr(sty, "map") else sty.applymap)(lambda v: VERDICT_STYLE.get(v, ""), subset=["Verdict"])


if page == "Executive Overview":
    s = I.summary(); st.title("Executive Overview")
    st.caption(f"Actuals through {s['data_last_month']} · forecast version {s.get('forecast_run', {}).get('model_version', 'n/a')}")
    k = st.columns(5)
    k[0].metric(f"Sales {s['data_last_month']}", num(s["last_month_sales"]), pct(s.get("last_month_vs_last_year_pct")) + " vs last year")
    k[1].metric("Year to date", num(s["ytd_sales"]), pct(s.get("ytd_vs_last_year_pct")) + " vs last year")
    k[2].metric(f"Forecast {s.get('next_month', '')}", num(s.get("next_month_forecast")), pct(s.get("next_month_vs_last_month_pct")) + " vs last month")
    k[3].metric("Next 3 months", num(s.get("next3_forecast")), pct(s.get("next3_vs_last3_pct")) + " vs last 3 months")
    acc = s["accuracy"]; live = acc.get("live"); bt = acc.get("backtest_last6")
    if live:
        k[4].metric("Forecast accuracy (live)", pct(live["accuracy"], False), f"bias {pct(live['Bias'])}", delta_color="off")
    elif bt:
        k[4].metric("Accuracy (backtest, 6 mo)", pct(1 - bt["WAPE"], False), f"bias {pct(bt['Bias'])}", delta_color="off")
    hist = I.actual_monthly(); ft = I.forecast_totals()
    fig = go.Figure()
    for seg in [c for c in ["EV", "IPS", "Solar"] if c in hist]:
        fig.add_bar(x=hist.month, y=hist[seg], name=seg, marker_color=C[seg])
    fig.add_scatter(x=ft.target_period, y=ft.upper, line=dict(width=0), mode="lines", showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=ft.target_period, y=ft.lower, fill="tonexty", fillcolor=C["band"], line=dict(width=0), mode="lines", name="80% range")
    fig.add_scatter(x=ft.target_period, y=ft.final, name="Forecast", line=dict(color=C["forecast"], width=3), mode="lines+markers")
    fig.update_layout(barmode="stack")
    st.plotly_chart(fig_layout(fig, "Monthly sales by segment and forecast", 420), use_container_width=True)
    c1, c2, c3 = st.columns([1, 1, 1])
    for col, title, key_ in ((c1, "Top growing (next 3 months vs last 3)", "top_growing"), (c2, "Top declining", "top_declining")):
        d = pd.DataFrame(s.get(key_, []))
        col.subheader(title)
        if not d.empty:
            col.dataframe(d.rename(columns={"product_name": "Product", "expected_change_units": "Δ units/month", "expected_change_pct": "Δ %"})
                          .drop(columns="sku").style.format({"Δ units/month": "{:+,.0f}", "Δ %": "{:+.0%}"}), hide_index=True, use_container_width=True)
    c3.subheader("Alerts")
    al = repo.alerts()
    for sev in ("high", "medium", "low"):
        c3.markdown(f"<span style='color:{C[sev]}'>●</span> **{sev.title()}**: {int((al.severity == sev).sum())}", unsafe_allow_html=True)
    c3.dataframe(al[al.severity == "high"][["message"]].head(8), hide_index=True, use_container_width=True)

elif page == "Forecast":
    st.title("Forecast"); sku = sku_picker("fc_sku")
    f = I.forecast[I.forecast.sku == sku]; a = I.actual_monthly(sku)
    fig = go.Figure()
    fig.add_scatter(x=a.month, y=a.sales, name="Actual", line=dict(color=C["actual"], width=2.5))
    fig.add_scatter(x=f.target_period, y=f.upper_bound, line=dict(width=0), mode="lines", showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=f.target_period, y=f.lower_bound, fill="tonexty", fillcolor=C["band"], line=dict(width=0), mode="lines", name="80% range")
    fig.add_scatter(x=f.target_period, y=f.forecast_value, name="System forecast", line=dict(color=C["forecast"], width=3), mode="lines+markers")
    if f.planner_override.notna().any():
        fig.add_scatter(x=f.target_period, y=f.final_forecast, name="Final (with overrides)", line=dict(color=C["live"], dash="dot"), mode="lines+markers")
    if f.plan_value.notna().any():
        fig.add_scatter(x=f.target_period, y=f.plan_value, name="Company plan", mode="markers", marker=dict(color=C["plan"], size=10, symbol="diamond"))
    st.plotly_chart(fig_layout(fig, f"{I.name(sku)}: history and forecast", 420), use_container_width=True)
    st.caption("The 80% range comes from this model's past errors in backtests; it describes uncertainty, it is not a guarantee.")
    show = f[["target_period", "horizon", "forecast_value", "lower_bound", "upper_bound", "model", "plan_value", "blended_value", "planner_override", "final_forecast", "sku_status", "note"]].copy()
    show["target_period"] = show.target_period.dt.strftime("%Y-%m")
    st.dataframe(show, hide_index=True, use_container_width=True)
    ch = I.champions[I.champions.sku == sku][["horizon", "model", "model_version", "reason"]]
    st.subheader("Champion model by horizon"); st.dataframe(ch, hide_index=True, use_container_width=True)
    st.subheader("How the forecast for one month evolved")
    hist_v = repo.forecast_history(sku)
    if not hist_v.empty:
        months = sorted(pd.to_datetime(hist_v.target_period).dt.strftime("%Y-%m").unique())
        tm = st.selectbox("Target month", months, index=len(months) - min(len(months), 6) if len(months) > 0 else 0)
        hv = hist_v[pd.to_datetime(hist_v.target_period).dt.strftime("%Y-%m") == tm]
        act = a.set_index(a.month.dt.strftime("%Y-%m"))["sales"].get(tm)
        hv = hv.assign(version_made_from_data_through=pd.to_datetime(hv.forecast_created_at).dt.strftime("%Y-%m"), actual=act)
        st.dataframe(hv[["version_made_from_data_through", "horizon", "forecast_value", "model", "model_version", "actual"]], hide_index=True, use_container_width=True)

elif page == "Actual vs Forecast":
    st.title("Actual vs Forecast"); sku = sku_picker("avf_sku"); months = st.slider("Months of history", 6, 36, 18)
    x = I.actual_vs_forecast(sku, months)
    fig = go.Figure()
    fig.add_scatter(x=x.month, y=x.sales, name="Actual", line=dict(color=C["actual"], width=2.5))
    fig.add_scatter(x=x.month, y=x.backtest_forecast_1m, name="Champion, 1 month ahead (backtest)", line=dict(color=C["backtest"]), mode="lines+markers")
    if "live_forecast_1m" in x:
        fig.add_scatter(x=x.month, y=x.live_forecast_1m, name="Issued forecast, 1 month ahead (live)", mode="markers", marker=dict(color=C["live"], size=11, symbol="x"))
    fig.add_scatter(x=x.month, y=x.future_forecast, name="Future forecast", line=dict(color=C["forecast"], width=3, dash="dash"))
    for m in settings.scoring_exclude_months:
        fig.add_vrect(x0=pd.Timestamp(m + "-01") - pd.Timedelta(days=15), x1=pd.Timestamp(m + "-01") + pd.Timedelta(days=15), fillcolor="grey", opacity=0.12, line_width=0)
    st.plotly_chart(fig_layout(fig, f"{I.name(sku)}: actual vs forecast", 440), use_container_width=True)
    if settings.scoring_exclude_months:
        st.caption(f"Grey: month(s) excluded from accuracy scoring ({', '.join(settings.scoring_exclude_months)}).")
    st.dataframe(x.assign(month=x.month.dt.strftime("%Y-%m")), hide_index=True, use_container_width=True)

elif page == "Plan vs Sales":
    st.title("Plan vs Sales")
    st.caption("Deviation = plan − sales. Positive means the plan was above sales (over-forecast); negative means below (under-forecast). "
               f"Within ±{TOLERANCE:.0%} counts as on target. Use the Filters in the sidebar.")
    sku_sel, first, last = plan_filters("ps")
    a = I.plan_analysis(sku_sel, first, last)
    g, score, nxt, rev = a["grid"], a["scorecard"].set_index("plan_type"), a["next_month"], a["revisions"]
    if g.empty:
        st.info("No data for these filters. Widen the segment, SKU or month range.")
        st.stop()
    sop, rf3 = a["monthly"]["S&OP"], a["monthly"]["ROFO3"]

    k = st.columns(4)
    if not nxt.empty:
        last_n = nxt.iloc[-1]
        k[0].metric(f"S&OP {last_n.next_month:%b %Y} vs {last_n.month:%b %Y} sales", pct(last_n.change_pct), last_n.direction.title(), delta_color="off")
    k[1].metric("S&OP bias (all months)", pct(score.loc["S&OP", "bias"]), "over-forecasting" if score.loc["S&OP", "bias"] > 0 else "under-forecasting", delta_color="off")
    k[2].metric("S&OP error (WAPE)", pct(score.loc["S&OP", "WAPE"], False))
    k[3].metric("ROFO3 bias (3 months ahead)", pct(score.loc["ROFO3", "bias"]), "over-forecasting" if score.loc["ROFO3", "bias"] > 0 else "under-forecasting", delta_color="off")

    tot = g.groupby("month")[["sales", "S&OP", "ROFO1", "ROFO2", "ROFO3"]].sum(min_count=1).reset_index()
    fig = go.Figure()
    fig.add_scatter(x=tot.month, y=tot.sales, name="Actual sales", line=dict(color=C["actual"], width=3), mode="lines+markers")
    for name, colr, dash in (("S&OP", C["plan"], "solid"), ("ROFO1", C["forecast"], "dot"), ("ROFO2", C["live"], "dot"), ("ROFO3", C["backtest"], "dash")):
        fig.add_scatter(x=tot.month, y=tot[name], name=name, line=dict(color=colr, dash=dash), mode="lines+markers")
    st.plotly_chart(fig_layout(fig, "Monthly sales against each plan", 420), use_container_width=True)

    st.subheader("Month by month: sales vs S&OP and vs ROFO3")
    st.caption(a["texts"]["S&OP"] + "  " + a["texts"]["ROFO3"])
    c1, c2 = st.columns(2)
    c1.markdown("**Sales vs S&OP**"); c1.dataframe(dev_table(sop, "S&OP"), hide_index=True, use_container_width=True)
    c2.markdown("**Sales vs ROFO3**"); c2.dataframe(dev_table(rf3, "ROFO3"), hide_index=True, use_container_width=True)
    dev_fig = go.Figure()
    dev_fig.add_bar(x=sop.month, y=sop.deviation_pct, name="S&OP deviation %", marker_color=C["plan"])
    dev_fig.add_bar(x=rf3.month, y=rf3.deviation_pct, name="ROFO3 deviation %", marker_color=C["backtest"])
    dev_fig.add_hrect(y0=-TOLERANCE, y1=TOLERANCE, fillcolor="grey", opacity=0.12, line_width=0)
    dev_fig.update_layout(barmode="group")
    st.plotly_chart(fig_layout(dev_fig, f"Deviation % by month (shaded band = ±{TOLERANCE:.0%} on target)", 320, ytitle="plan vs sales"), use_container_width=True)

    st.subheader("Next month's S&OP against the current situation")
    st.caption("For each month with sales: the S&OP made for the following month, compared with this month's sales. "
               "If sales stay at this level, a plan above it over-forecasts and a plan below it under-forecasts.")
    if nxt.empty:
        st.write("No S&OP for a month after the sales months yet.")
    else:
        risk = {"PLAN ABOVE CURRENT": "Over-forecast risk if sales stay flat", "PLAN BELOW CURRENT": "Under-forecast risk if sales keep rising",
                "IN LINE WITH CURRENT": "Plan matches current level", "n/a": "n/a"}
        nd = pd.DataFrame({"Sales month": nxt.month.dt.strftime("%b %Y"), "Sales that month": nxt.sales_now,
                           "Next month": nxt.next_month.dt.strftime("%b %Y"), "S&OP for next month": nxt.plan_next,
                           "Change %": nxt.change_pct, "Position": nxt.direction, "What it means": nxt.direction.map(risk)})
        sty = nd.style.format({"Sales that month": "{:,.0f}", "S&OP for next month": "{:,.0f}", "Change %": "{:+.1%}"}, na_rep="n/a")
        st.dataframe((sty.map if hasattr(sty, "map") else sty.applymap)(lambda v: VERDICT_STYLE.get(v, ""), subset=["Position"]),
                     hide_index=True, use_container_width=True)

    st.subheader("ROFO1, ROFO2 and ROFO3 against sales")
    st.caption("Horizons: ROFO1 is made 1 month before the month, ROFO2 2 months before, ROFO3 3 months before. "
               "All three are scored on the same SKU-months so they compare fairly.")
    rofo_names = ["ROFO1", "ROFO2", "ROFO3"]
    rs = pd.DataFrame({"Plan": rofo_names, "Months ahead": [int(score.loc[n, "horizon_months"]) for n in rofo_names],
                       "SKU-months": [int(score.loc[n, "rows"]) for n in rofo_names],
                       "Bias": [score.loc[n, "bias"] for n in rofo_names], "Error (WAPE)": [score.loc[n, "WAPE"] for n in rofo_names]})
    st.dataframe(rs.style.format({"Bias": "{:+.1%}", "Error (WAPE)": "{:.1%}"}, na_rep="n/a"), hide_index=True, use_container_width=True)
    for line in a["texts"]["scorecard"]:
        if any(line.startswith(n) for n in rofo_names):
            st.markdown(f"- {line}")

    st.markdown("**How the plan changed as the month got closer**")
    if rev.empty:
        st.write("No month has ROFO1, ROFO2 and ROFO3 together with sales yet.")
    else:
        rv = pd.DataFrame({"Month": rev.month.dt.strftime("%b %Y"), "Sales": rev.sales, "ROFO3": rev.ROFO3, "ROFO2": rev.ROFO2,
                           "ROFO1": rev.ROFO1, "Change ROFO3→ROFO2": rev.rev_3_to_2, "Change ROFO2→ROFO1": rev.rev_2_to_1,
                           "Closest to sales": rev.closest})
        st.dataframe(rv.style.format({c: "{:,.0f}" for c in ["Sales", "ROFO3", "ROFO2", "ROFO1"]} |
                                     {c: "{:+,.0f}" for c in ["Change ROFO3→ROFO2", "Change ROFO2→ROFO1"]}),
                     hide_index=True, use_container_width=True)
        st.info(a["texts"]["revisions"])
        rfig = go.Figure()
        for name, colr in (("ROFO1", C["forecast"]), ("ROFO2", C["live"]), ("ROFO3", C["backtest"])):
            rfig.add_bar(x=rev.month, y=rev[f"dev_{name}_pct"], name=name, marker_color=colr)
        rfig.update_layout(barmode="group")
        st.plotly_chart(fig_layout(rfig, "Deviation % of each ROFO against sales", 320, ytitle="plan vs sales"), use_container_width=True)

elif page == "S&OP Review":
    st.title("S&OP Review")
    st.caption("Choose the month you are planning. The trend is the 3 months before it: actual where the month is closed, "
               "forecast where it is not. Deviation = ROFO1 minus forecast (or trend), as a share of the forecast (or trend).")
    fc_all = repo.forecasts()
    fc_all = fc_all.assign(forecast_value=fc_all["final_forecast"].fillna(fc_all["forecast_value"]))
    plans_all = repo.plans()
    r1_months = sorted(pd.to_datetime(plans_all.loc[plans_all.plan_type == "ROFO1", "month"]).dt.strftime("%Y-%m").unique())
    fc_months = sorted(pd.to_datetime(fc_all["target_period"]).dt.strftime("%Y-%m").unique())
    months_avail = sorted(set(r1_months) | set(fc_months))
    default = max(r1_months) if r1_months else months_avail[-1]
    c_a, c_b = st.columns([1, 2])
    target = c_a.selectbox("Month to plan", months_avail, index=months_avail.index(default), key="sop_month")
    seg_all = sorted(I.products["category"].dropna().unique())
    seg_sel = c_b.multiselect("Segment", seg_all, default=seg_all, key="sop_seg")
    last_actual = str(I.last_month.date())[:7]
    segs = I.products.set_index("sku")["category"]
    acts = I.actuals[["sku", "month", "sales_quantity"]].rename(columns={"sales_quantity": "sales"})
    df = review_month(acts, plans_all, fc_all[["sku", "target_period", "forecast_value"]], target, last_actual, segments=segs)
    if df.empty:
        st.info(f"No ROFO1 or forecast for {target}. Upload the plans for that month, or pick another month.")
        st.stop()
    df = df[df.segment.isin(seg_sel)]
    if df.empty:
        st.info("No SKUs in the selected segments."); st.stop()
    al = review_alerts(df)
    tot = df[["trend_level", "rofo1", "forecast", "rofo1_last_year", "prev_month_forecast"]].sum()
    k = st.columns(6)
    k[0].metric(f"ROFO1 {target}", num(tot.rofo1), f"{len(df)} SKUs", delta_color="off")
    k[1].metric("Forecast", num(tot.forecast), pct(tot.rofo1 / tot.forecast - 1) + " ROFO1 vs forecast", delta_color="off")
    k[2].metric("Trend (3 months)", num(tot.trend_level), pct(tot.rofo1 / tot.trend_level - 1) + " ROFO1 vs trend", delta_color="off")
    k[3].metric("YoY", pct(tot.rofo1 / tot.rofo1_last_year - 1), f"last year {num(tot.rofo1_last_year)}", delta_color="off")
    mom_base = tot.prev_month_forecast
    k[4].metric("MoM", pct(tot.rofo1 / mom_base - 1) if mom_base and mom_base > 0 else "n/a",
                f"last month forecast or actual {num(mom_base)}", delta_color="off")
    k[5].metric("Alerts", f"{int((al.severity == 'HIGH').sum())} HIGH" if not al.empty else "0 HIGH",
                f"{int((al.severity == 'MEDIUM').sum())} medium" if not al.empty else "", delta_color="off")
    if target > last_actual:
        st.caption(f"Actuals are closed through {last_actual}. Months after it use the forecast, so the trend includes forecast months.")

    st.subheader("Segment summary")
    sg = segment_totals(df)
    st.dataframe(sg.style.format({c: "{:,.0f}" for c in ["trend_level", "rofo1", "forecast", "rofo1_last_year", "prev_month_forecast"]} |
                                 {c: "{:+.1%}" for c in ["ROFO1 vs trend", "ROFO1 vs forecast", "ROFO1 YoY", "ROFO1 MoM (vs last month forecast)"]}, na_rep="n/a"),
                 hide_index=True, use_container_width=True)

    st.subheader("Over- and under-forecast SKUs")
    st.caption(f"ROFO1 more than {TOLERANCE_SOP:.0%} above or below the forecast. Sorted by the unit gap.")
    dv = df.assign(gap=df.rofo1 - df.forecast)
    over = dv[dv.dev_vs_forecast > TOLERANCE_SOP].sort_values("gap", ascending=False)
    under = dv[dv.dev_vs_forecast < -TOLERANCE_SOP].sort_values("gap")
    cols = ["sku", "segment", "rofo1", "forecast", "gap", "dev_vs_forecast", "trend_level", "dev_vs_trend", "yoy_rofo1", "mom_rofo1"]
    ren = {"sku": "SKU", "segment": "Segment", "rofo1": "ROFO1", "forecast": "Forecast", "gap": "Gap units", "dev_vs_forecast": "vs forecast",
           "trend_level": "Trend", "dev_vs_trend": "vs trend", "yoy_rofo1": "YoY", "mom_rofo1": "MoM"}
    fmt = {"ROFO1": "{:,.0f}", "Forecast": "{:,.0f}", "Gap units": "{:+,.0f}", "Trend": "{:,.0f}", "vs forecast": "{:+.0%}",
           "vs trend": "{:+.0%}", "YoY": "{:+.0%}", "MoM": "{:+.0%}"}
    c_o, c_u = st.columns(2)
    c_o.markdown(f"**Over-forecast: plan above forecast ({len(over)})**")
    c_o.dataframe(over[cols].rename(columns=ren).style.format(fmt, na_rep="n/a"), hide_index=True, use_container_width=True)
    c_u.markdown(f"**Under-forecast: plan below forecast ({len(under)})**")
    c_u.dataframe(under[cols].rename(columns=ren).style.format(fmt, na_rep="n/a"), hide_index=True, use_container_width=True)

    st.subheader("Trend of the last 3 months, with the forecast for open months")
    trend_cols = [c for c in df.columns if c.endswith("(A)") or c.endswith("(F)")]
    tt = df[["sku", "segment"] + trend_cols + ["trend_level", "trend_last_year", "yoy_trend", "rofo1", "rofo1_last_year", "yoy_rofo1",
                                               "prev_month_forecast", "mom_rofo1", "forecast", "S&OP"]]
    st.dataframe(tt.style.format({c: "{:,.0f}" for c in trend_cols + ["trend_level", "trend_last_year", "rofo1", "rofo1_last_year", "prev_month_forecast", "forecast", "S&OP"]} |
                                 {c: "{:+.0%}" for c in ["yoy_trend", "yoy_rofo1", "mom_rofo1"]}, na_rep="n/a"),
                 hide_index=True, use_container_width=True, height=420)

    st.subheader("Charts")
    seg_chart = go.Figure()
    for col_, name_, colr in (("trend_level", "Trend", "#6250d6"), ("forecast", "Forecast", "#2a78d6"), ("rofo1", f"ROFO1 {target}", "#eb6834")):
        seg_chart.add_bar(x=sg.segment, y=sg[col_], name=name_, marker_color=colr)
    seg_chart.update_layout(barmode="group", title=f"{target}: ROFO1 against trend and forecast, by segment", height=380, yaxis_title="units")
    st.plotly_chart(seg_chart, use_container_width=True)
    gap = dv.reindex(dv.gap.abs().sort_values(ascending=False).index).head(20)
    gap_chart = go.Figure(go.Bar(x=gap.sku.astype(str) + " · " + gap.segment.astype(str), y=gap.gap, marker_color=[SEG_COLORS.get(x, "#888") for x in gap.segment]))
    gap_chart.update_layout(title="Largest unit gaps: ROFO1 minus forecast", height=380, yaxis_title="units", xaxis_tickangle=-45)
    st.plotly_chart(gap_chart, use_container_width=True)

    st.subheader("Alerts")
    if al.empty:
        st.write("No alerts for this month.")
    else:
        st.dataframe(al.style.map(lambda v: {"HIGH": "color:#e34948;font-weight:600", "MEDIUM": "color:#c98a00", "LOW": "color:#777"}.get(v, ""), subset=["severity"]),
                     hide_index=True, use_container_width=True)
    st.download_button("Download this review (CSV)", df.to_csv(index=False).encode(), file_name=f"sop_review_{target}.csv", mime="text/csv")

elif page == "Forecast Accuracy":
    st.title("Forecast Accuracy"); h = st.radio("Horizon (months ahead)", [1, 2, 3, 6], horizontal=True)
    acc = I.accuracy(None, h); c = st.columns(4)
    if acc.get("live"):
        c[0].metric("Live WAPE", pct(acc["live"]["WAPE"], False)); c[1].metric("Live bias", pct(acc["live"]["Bias"]))
    if acc.get("backtest_last6"):
        c[2].metric("Backtest WAPE (6 mo)", pct(acc["backtest_last6"]["WAPE"], False)); c[3].metric("Backtest bias (6 mo)", pct(acc["backtest_last6"]["Bias"]))
    tr = I.accuracy_trend(h)
    if not tr.empty:
        fig = go.Figure()
        for src, col in (("backtest", C["backtest"]), ("live", C["live"])):
            d = tr[(tr.source == src) & ~tr.excluded]
            fig.add_scatter(x=d.month, y=d.WAPE, name=f"WAPE ({src})", line=dict(color=col), mode="lines+markers")
            fig.add_scatter(x=d.month, y=d.Bias, name=f"Bias ({src})", line=dict(color=col, dash="dot"), mode="lines")
        fig.add_hline(y=0, line_color="grey", line_width=1)
        st.plotly_chart(fig_layout(fig, "Monthly accuracy trend (WAPE lower is better; bias + = over-forecast)", 380, "share of actual"), use_container_width=True)
    rk = T.call("get_accuracy_ranking", {"n": 15})
    if "worst_by_WAPE" in rk:
        st.subheader(f"Hardest SKUs to forecast ({rk['window']})")
        st.dataframe(pd.DataFrame(rk["worst_by_WAPE"]), hide_index=True, use_container_width=True)
    st.subheader("Forecast bias by SKU"); st.dataframe(I.bias_by_sku(), hide_index=True, use_container_width=True)
    ev = repo.evaluations()
    if not ev.empty:
        st.subheader("Evaluated live forecasts"); st.dataframe(ev, hide_index=True, use_container_width=True)

elif page == "Model Performance":
    st.title("Model Performance"); h = st.radio("Horizon (months ahead)", [1, 2, 3, 6], horizontal=True)
    mp = I.model_performance(h)
    if not mp.empty:
        mp = mp.sort_values("skill_vs_naive")
        fig = go.Figure(go.Bar(x=mp.skill_vs_naive, y=mp.method, orientation="h", marker_color=[C["forecast"] if v >= 0 else C["plan"] for v in mp.skill_vs_naive],
                               text=[f"{v:+.0%}" for v in mp.skill_vs_naive], textposition="outside"))
        st.plotly_chart(fig_layout(fig, "Skill vs naive, last 12 months of backtest (+ = less error than naive)", 460, ""), use_container_width=True)
        st.dataframe(mp.sort_values("WAPE"), hide_index=True, use_container_width=True)
    st.subheader("Champion models"); ch = I.champions
    if not ch.empty:
        st.dataframe(ch[ch.horizon == h][["sku", "product_name", "category", "model", "model_version", "reason"]], hide_index=True, use_container_width=True)
    st.subheader("All models for one SKU"); sku = sku_picker("mp_sku")
    sc = repo.model_scores(sku=sku); st.dataframe(sc[sc.horizon == h], hide_index=True, use_container_width=True)

elif page == "SKU Intelligence":
    st.title("SKU Intelligence")
    g = I.growth(); p = I.products; b = I.bias_by_sku(); al = repo.alerts()
    ch1 = I.champions[I.champions.horizon == 1][["sku", "model"]].rename(columns={"model": "champion_1m"}) if not I.champions.empty else pd.DataFrame(columns=["sku", "champion_1m"])
    acc = I._scored(I.champion_backtest(1))
    accd = (acc[acc.target > acc.target.max() - pd.DateOffset(months=6)].groupby("Code")
            .apply(lambda x: (x.forecast - x.actual).abs().sum() / x.actual.sum() if x.actual.sum() > 0 else float("nan"), include_groups=False)
            .rename("WAPE_6m").reset_index().rename(columns={"Code": "sku"})) if not acc.empty else pd.DataFrame(columns=["sku", "WAPE_6m"])
    t = (p[["sku", "product_name", "category", "status", "demand_pattern"]].merge(g[["sku", "last3_avg", "yoy_change_pct", "next3_forecast_avg", "expected_change_pct"]], on="sku", how="left")
         .merge(ch1, on="sku", how="left").merge(accd, on="sku", how="left").merge(b[["sku", "bias"]] if not b.empty else pd.DataFrame(columns=["sku", "bias"]), on="sku", how="left"))
    t["alerts"] = t.sku.map(al.sku.value_counts()).fillna(0).astype(int)
    t["high_alerts"] = t.sku.map(al[al.severity == "high"].sku.value_counts()).fillna(0).astype(int)
    t["risk"] = pd.cut(t.high_alerts * 2 + (t.WAPE_6m.fillna(0.5) > 0.4).astype(int) + (t.bias.abs().fillna(0) > 0.25).astype(int) + (t.status != "ACTIVE").astype(int),
                       [-1, 0, 2, 99], labels=["Low", "Medium", "High"])
    seg = st.multiselect("Segment", sorted(t.category.dropna().unique()), default=sorted(t.category.dropna().unique()))
    t = t[t.category.isin(seg)].sort_values(["risk", "last3_avg"], ascending=[False, False])
    st.dataframe(t.style.format({"last3_avg": "{:,.0f}", "next3_forecast_avg": "{:,.0f}", "yoy_change_pct": "{:+.0%}", "expected_change_pct": "{:+.0%}",
                                 "WAPE_6m": "{:.0%}", "bias": "{:+.0%}"}, na_rep="–"), hide_index=True, use_container_width=True, height=620)

elif page == "Alerts & Overrides":
    st.title("Alerts & Overrides"); al = repo.alerts()
    sev = st.multiselect("Severity", ["high", "medium", "low"], default=["high", "medium"])
    st.dataframe(al[al.severity.isin(sev)][["severity", "alert_type", "sku", "message"]], hide_index=True, use_container_width=True, height=360)
    st.subheader("Planner override")
    with st.form("override"):
        sku = sku_picker("ov_sku"); f = I.forecast[I.forecast.sku == sku]
        months = f.target_period.dt.strftime("%Y-%m").tolist()
        c = st.columns(3); tm = c[0].selectbox("Month", months)
        cur = f[f.target_period.dt.strftime("%Y-%m") == tm]
        sysv = float(cur.forecast_value.iloc[0]) if not cur.empty else 0.0
        c[1].metric("System forecast", num(sysv))
        val = c[2].number_input("Planner value", min_value=0.0, value=sysv, step=10.0)
        reason = st.text_input("Reason (required)", placeholder="e.g. confirmed customer order")
        user = st.text_input("Your name", value=os.getenv("USER", "planner"))
        if st.form_submit_button("Save override", type="primary"):
            try:
                repo.add_override(sku, pd.Timestamp(tm + "-01"), val, reason, user); st.success("Override saved."); st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    ov = repo.overrides()
    if not ov.empty:
        ov = ov.assign(difference=ov.planner_override - ov.system_forecast); st.dataframe(ov, hide_index=True, use_container_width=True)
        rm = st.selectbox("Remove an override", [""] + [f"{r.sku} {pd.Timestamp(r.target_period):%Y-%m}" for r in ov.itertuples()])
        if rm and st.button("Remove"):
            s_, m_ = rm.split(); repo.remove_override(s_, pd.Timestamp(m_ + "-01")); st.rerun()

elif page == "Raw Materials":
    st.title("Raw Materials")
    M = MaterialsInsights(repo); status = M.status()

    def bom_uploader(label):
        c = st.columns(2)
        mf = c[0].file_uploader("SFG → FG map (.xlsx, sheet 'battery', no header)", type=["xlsx"], key=f"map_{label}")
        bf = c[1].file_uploader("BOM workbook (.xlsx: POLYPROPYLENE, GAUNLET, SEPERATOR)", type=["xlsx"], key=f"bom_{label}")
        if mf and bf and st.button(label, type="primary"):
            d = Path(tempfile.mkdtemp()); mp = d / mf.name; bp = d / bf.name; mp.write_bytes(mf.getvalue()); bp.write_bytes(bf.getvalue())
            try:
                ms = MaterialsService(repo, settings); out = ms.upload_bom(mp, bp, mf.name, bf.name); calc = ms.compute_requirements()
                st.success(f"BOM version {out['version_id']} stored: {out['bom_lines']} BOM lines, {out['raw_materials']} raw materials, "
                           f"{out['errors']} errors / {out['warnings']} warnings. RM requirements: {calc['status']}.")
                st.rerun()
            except UploadError as exc:
                st.error(str(exc))

    if not status["bom_loaded"]:
        st.info(status["message"]); bom_uploader("Upload BOM"); st.stop()

    s_ = status["summary"]
    st.caption(f"BOM version {status['bom_version']} · {s_['fg_sfg_pairs']} batteries · {s_['bom_lines']} BOM lines · {s_['raw_materials']} raw materials · "
               f"validation: {s_['errors']} errors, {s_['warnings']} warnings")
    if status.get("requirements_use_older_bom"):
        st.warning(status["note"])
    cov = M.coverage(); bad = cov[cov.bom_status != "complete"]
    if not bad.empty:
        st.warning(f"{len(bad)} forecast SKU(s) have no complete BOM: their raw materials are missing or understated.")
        st.dataframe(bad[["sku", "product_name", "status", "bom_status", "missing_types"]], hide_index=True, use_container_width=True)

    if M.lines.empty:
        st.info("No RM requirements yet for the latest forecast.")
        if st.button("Calculate RM requirements", type="primary"):
            MaterialsService(repo, settings).compute_requirements(); st.rerun()
        st.stop()

    rm_type = st.radio("Material", ["PP", "GAUNTLET", "SEPARATOR"], horizontal=True)
    req = M.requirements(rm_type=rm_type)
    unit = req.unit.iloc[0] if not req.empty else ""
    fig = go.Figure()
    for code, g in req.groupby("rm_code"):
        desc = g.description.iloc[0] if g.description.notna().any() else ""
        fig.add_bar(x=g.target_period, y=g.rm_qty, name=f"{code} {desc}"[:45])
    fig.update_layout(barmode="stack")
    st.plotly_chart(fig_layout(fig, f"{rm_type} required by the latest forecast ({unit})", 420, unit), use_container_width=True)
    wide = M.requirements_wide(rm_type=rm_type)
    month_cols = [c for c in wide.columns if c[:2] == "20"] + ["total"]
    st.dataframe(wide.style.format({c: "{:,.0f}" if unit == "pcs" else "{:,.1f}" for c in month_cols}), hide_index=True, use_container_width=True)
    st.caption("Exact explosion of the final forecast (planner override if any, else system forecast) × BOM quantity per battery. "
               "Piece quantities can be fractional because forecasts are; round up when ordering.")

    st.subheader("What drives one raw material")
    codes = req.drop_duplicates("rm_code").assign(label=lambda d: d.rm_code + " | " + d.description.fillna(""))
    pick = st.selectbox("Raw material", codes.label.tolist())
    if pick:
        months_ = ["all"] + sorted(req.target_period.dt.strftime("%Y-%m").unique())
        mth = st.selectbox("Month", months_)
        dr = M.drivers(pick.split(" | ")[0], month=None if mth == "all" else mth)
        st.dataframe(dr.style.format({"fg_qty": "{:,.0f}", "rm_qty": "{:,.1f}", "share": "{:.0%}"}), hide_index=True, use_container_width=True)

    pv = M.plan_vs_forecast()
    if not pv.empty:
        st.subheader("RM by system forecast vs by ROFO1 plan (same SKU-months)")
        pv = pv[pv.rm_type == rm_type].assign(target_period=lambda d: d.target_period.dt.strftime("%Y-%m"))
        st.dataframe(pv.style.format({"forecast_rm_qty": "{:,.0f}", "plan_rm_qty": "{:,.0f}", "difference": "{:+,.0f}", "plan_vs_forecast_pct": "{:+.0%}"}, na_rep="–"),
                     hide_index=True, use_container_width=True)

    st.subheader("BOM of one battery")
    sku_b = sku_picker("bom_sku")
    try:
        b = M.bom_for_sku(sku_b)
        st.write(f"FG **{b['fg_sku']}** → SFG **{b['sfg_code']}** {b['sfg_description'] or ''} · "
                 + ("complete BOM" if b["bom_complete"] else f"⚠️ incomplete BOM, missing {b['missing_types']}"))
        st.dataframe(b["lines"], hide_index=True, use_container_width=True)
    except KeyError as exc:
        st.warning(str(exc).strip("'\""))

    st.subheader("Duplicate material codes")
    st.caption("When two codes are the same material, plan the old code as the one you buy. The BOM is kept as uploaded; "
               "the merge is applied when RM needs are calculated.")
    al = repo.rm_aliases()
    if not al.empty:
        st.dataframe(al, hide_index=True, use_container_width=True)
    with st.form("alias"):
        rmm = M.rm_master.assign(label=lambda d: d.rm_code + " | " + d.rm_type + " | " + d.description.fillna(""))
        c = st.columns(2)
        old_l = c[0].selectbox("Old code (stop planning)", rmm.label.tolist())
        new_l = c[1].selectbox("Plan it as", rmm.label.tolist())
        reason = st.text_input("Reason (required)", placeholder="e.g. same gauntlet, 201820 is the active code")
        user_a = st.text_input("Your name", value=os.getenv("USER", "planner"), key="alias_user")
        if st.form_submit_button("Save alias and recalculate"):
            try:
                MaterialsService(repo, settings).add_alias(old_l.split(" | ")[0], new_l.split(" | ")[0], reason, user_a); st.rerun()
            except UploadError as exc:
                st.error(str(exc))
    if not al.empty:
        rm_ = st.selectbox("Remove an alias", [""] + al.old_code.tolist())
        if rm_ and st.button("Remove alias and recalculate"):
            MaterialsService(repo, settings).remove_alias(rm_); st.rerun()

    with st.expander("Upload a new BOM version / recalculate"):
        st.write("A new upload creates a new BOM version; older versions are kept so past RM plans stay reproducible.")
        bom_uploader("Upload new BOM version")
        if st.button("Recalculate RM for the latest forecast (e.g. after planner overrides)"):
            MaterialsService(repo, settings).compute_requirements(); st.rerun()
        rep = pd.DataFrame(repo.bom_report())
        if not rep.empty:
            st.subheader("Validation report of the current BOM version")
            st.dataframe(rep, hide_index=True, use_container_width=True)


    st.subheader("Orders to place: stock, purchase orders and lead time")
    st.caption("Upload your stock, open purchase orders and lead times (template below). Without a stock file every requirement is shown as to-buy.")
    from src.materials.planner import plan_orders, read_supply, write_template
    tpl_path = write_template(Path(tempfile.mkdtemp()) / "rm_stock_po_template.xlsx")
    st.download_button("Download the input template", tpl_path.read_bytes(), file_name="rm_stock_po_template.xlsx", key="rm_tpl")
    up_supply = st.file_uploader("Stock, open POs and lead times (.xlsx)", type=["xlsx"], key="rm_supply")
    basis = st.radio("Requirement basis", ["Final forecast", "ROFO1 plan"], horizontal=True, key="rm_basis")
    supply = None
    if up_supply is not None:
        try:
            sp = Path(tempfile.mkdtemp()) / up_supply.name; sp.write_bytes(up_supply.getvalue())
            supply = read_supply(sp)
        except ValueError as exc:
            st.error(f"Supply file not accepted: {exc}")
    req_all = M.requirements(source="final_forecast" if basis == "Final forecast" else "ROFO1")
    plan_rm, bal_rm = plan_orders(req_all, supply, pd.Timestamp.today().normalize())
    if supply is None:
        st.warning("No stock file uploaded: every requirement is shown as to-buy until stock is entered.")
    if plan_rm.empty:
        st.info("No raw-material requirements for the current or future months.")
    else:
        kk = st.columns(3)
        kk[0].metric("Overdue (order now)", int(plan_rm.status.str.startswith("OVERDUE").sum()))
        kk[1].metric("Order by a future date", int(plan_rm.status.str.startswith("ORDER").sum()))
        kk[2].metric("Total to order", f"{plan_rm.order_qty.sum():,.0f}")
        cols_rm = ["rm_code", "rm_type", "description", "unit", "on_hand", "open_po_qty", "requirement_horizon", "first_shortage_month",
                   "lead_time_days", "lead_time_source", "moq", "release_by", "order_qty", "status"]
        st.dataframe(plan_rm[cols_rm].style.format({"on_hand": "{:,.0f}", "open_po_qty": "{:,.0f}", "requirement_horizon": "{:,.0f}",
                                                    "order_qty": "{:,.0f}", "moq": "{:,.0f}", "lead_time_days": "{:,.0f}"}, na_rep="n/a"),
                     hide_index=True, use_container_width=True)
        st.download_button("Download order plan (CSV)", plan_rm.to_csv(index=False).encode(), file_name="rm_order_plan.csv", mime="text/csv", key="rm_csv")
        if supply is not None and "Open_PO" in supply:
            st.markdown("**Open purchase orders**")
            st.dataframe(supply["Open_PO"].sort_values("receipt_date"), hide_index=True, use_container_width=True)
        pick = st.selectbox("Projected balance for material", list(plan_rm.rm_code), key="rm_pick")
        b_ = bal_rm[bal_rm.rm_code == pick].sort_values("month")
        fig_b = go.Figure()
        fig_b.add_bar(x=b_.month, y=b_.requirement, name="Requirement", marker_color="#eb6834")
        fig_b.add_bar(x=b_.month, y=b_.incoming, name="Incoming PO", marker_color="#1baf7a")
        fig_b.add_scatter(x=b_.month, y=b_.projected_balance, name="Projected balance", mode="lines+markers", line=dict(color="#6250d6"))
        fig_b.update_layout(barmode="group", title=f"Material {pick}: requirement, incoming and projected balance", height=380, yaxis_title="units")
        st.plotly_chart(fig_b, use_container_width=True)
elif page == "Data & Updates":
    st.title("Data & Updates")
    st.write(f"Actuals loaded through **{str(I.last_month.date())[:7]}**. Upload the next completed month (same columns as the Sales sheet).")
    f = st.file_uploader("Monthly actuals file", type=["xlsx", "xls", "csv"])
    rep = st.checkbox("This file revises month(s) already loaded (old values are kept as revisions)")
    if f and st.button("Update forecast", type="primary"):
        tmp = Path(tempfile.mkdtemp()) / f.name; tmp.write_bytes(f.getvalue())
        with st.spinner("Validating, evaluating last forecasts, re-running backtests, reselecting champions, forecasting..."):
            try:
                out = ForecastService(repo, settings).monthly_update(tmp, f.name, replace_existing=rep)
                st.success(f"Loaded {', '.join(out['ingest']['months'])}. Evaluated {out['evaluated_forecasts']} previous forecasts. "
                           f"New forecast version {out['run']['model_version']}.")
                for w in out["ingest"]["warnings"]:
                    st.warning(w)
            except UploadError as exc:
                st.error(str(exc))
    st.subheader("Forecast versions"); st.dataframe(repo.forecast_runs().drop(columns=["summary"]), hide_index=True, use_container_width=True)
    st.subheader("Uploads"); st.dataframe(repo.uploads(), hide_index=True, use_container_width=True)
    rv = repo.revisions()
    if not rv.empty:
        st.subheader("Revised actuals"); st.dataframe(rv, hide_index=True, use_container_width=True)

elif page == "AI Analyst":
    st.title("AI Analyst")
    st.caption("Answers come from the forecasting database through tools; the assistant does not invent numbers.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("tools"):
                st.caption("Tools used: " + ", ".join(m["tools"]))
    examples = ["Which products need planner attention?", "What is the forecast for Power King PK225 Wet next month?",
                "Which SKUs have persistent forecast bias?", "Which model is performing best?"]
    q = st.chat_input("Ask about forecasts, accuracy, trends...")
    cols = st.columns(len(examples))
    for c_, e in zip(cols, examples):
        if c_.button(e, use_container_width=True):
            q = e
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        with st.spinner("Analysing..."):
            ans = build_agent(repo, settings).ask(q, st.session_state.chat[:-1])
        repo.audit("agent_question", {"question": q[:500], "tools": [t["tool"] for t in ans.tool_calls], "error": ans.error})
        st.session_state.chat.append({"role": "assistant", "content": ans.answer, "tools": [t["tool"] for t in ans.tool_calls]})
        st.rerun()
