"""Build the December ROFO1 report: HTML (interactive charts) and Excel (tables).

Run:  python -m src.analysis.build_rofo_report --actuals <main history xlsx> --template <monthly template xlsx>
                 --forecast-db <sqlite url> --tenant <tenant> --target 2026-12 --out <folder>
Trend (default): Sep 2026 actual, Oct 2026 actual, Nov 2026 forecast.  A second trend excludes Oct as a check.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from src.analysis.rofo_review import alerts, review, segment_totals, summary

SEV_COLOR = {"HIGH": "#e34948", "MEDIUM": "#eda100", "LOW": "#52514e"}
SEG_COLOR = {"EV": "#2a78d6", "IPS": "#eb6834", "Solar": "#1baf7a"}


def load(actuals_path, template_path, forecasts: pd.DataFrame):
    A = pd.read_excel(actuals_path, sheet_name="Sales")
    act = pd.DataFrame({"sku": A.Code.astype(str), "month": A.Month, "sales": A.sales})
    tpl = pd.read_excel(template_path, sheet_name="Sales"); tpl["sku"] = tpl.Code.astype(str)
    r1 = tpl[["sku", "Month", "ROFO1"]].rename(columns={"Month": "month", "ROFO1": "value"})
    seg = tpl.drop_duplicates("sku").set_index("sku").SEGMENT
    f = forecasts[["sku", "target_period", "forecast_value"]]
    return act, r1, f, seg


def fig_bars(df_seg):
    fig = go.Figure()
    for col, name, color in (("rofo1_last_year", "Last year (Dec 2025 actual)", "#c9c8c4"), ("trend_level", "Trend (Sep, Oct, Nov F)", "#6250d6"),
                             ("forecast", "Forecast Dec", "#2a78d6"), ("rofo1", "ROFO1 Dec", "#eb6834")):
        fig.add_bar(x=df_seg.segment, y=df_seg[col], name=name, marker_color=color)
    fig.update_layout(barmode="group", title="December ROFO1 against trend, forecast and last year (by segment)", height=420, yaxis_title="units")
    return fig


def fig_changes(df_seg):
    fig = go.Figure()
    fig.add_bar(x=df_seg.segment, y=df_seg["ROFO1 vs trend"], name="vs trend")
    fig.add_bar(x=df_seg.segment, y=df_seg["ROFO1 vs forecast"], name="vs forecast")
    fig.add_bar(x=df_seg.segment, y=df_seg["ROFO1 YoY"], name="YoY (vs Dec 2025)")
    fig.add_bar(x=df_seg.segment, y=df_seg["ROFO1 MoM (vs last month forecast)"], name="MoM (vs Nov forecast)")
    fig.update_layout(barmode="group", title="ROFO1 change by segment (%)", height=400, yaxis_tickformat="+.0%")
    return fig


def fig_scatter(df):
    d = df.copy()
    d["sev"] = np.where((d.dev_vs_trend.abs() > 0.2) & (d.dev_vs_forecast.abs() > 0.2), "HIGH",
                        np.where((d.dev_vs_trend.abs() > 0.2) | (d.dev_vs_forecast.abs() > 0.2), "MEDIUM", "ok"))
    fig = go.Figure()
    hi = max(d.trend_level.max(), d.rofo1.max(), d.forecast.max()) * 1.1
    fig.add_scatter(x=[1, hi], y=[1, hi], mode="lines", line=dict(color="#888", dash="dash"), name="ROFO1 = trend")
    fig.add_scatter(x=[1, hi], y=[0.8, hi * 0.8], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=[1, hi], y=[1.2, hi * 1.2], mode="lines", fill="tonexty", fillcolor="rgba(128,128,128,0.12)", line=dict(width=0), name="±20% band")
    for sev, color in (("ok", "#52514e"), ("MEDIUM", SEV_COLOR["MEDIUM"]), ("HIGH", SEV_COLOR["HIGH"])):
        x = d[d.sev == sev]
        fig.add_scatter(x=x.trend_level, y=x.rofo1, mode="markers", name=f"{sev}", marker=dict(color=color, size=9),
                        text=x.sku + " (" + x.segment.astype(str) + ")", hovertemplate="%{text}<br>trend %{x:,.0f}<br>ROFO1 %{y:,.0f}<extra></extra>")
    fig.update_layout(title="ROFO1 against trend per SKU (log scale)", xaxis=dict(type="log", title="trend (units)"),
                      yaxis=dict(type="log", title="ROFO1 Dec (units)"), height=520)
    return fig


def fig_gap(df, col, title):
    d = df.reindex(df[col].abs().sort_values(ascending=False).index).head(20)
    fig = go.Figure(go.Bar(x=d.sku.astype(str) + " · " + d.segment.astype(str), y=d[col],
                           marker_color=[SEG_COLOR.get(s, "#888") for s in d.segment]))
    fig.update_layout(title=title, height=420, yaxis_title="units (ROFO1 − basis)", xaxis_tickangle=-45)
    return fig


def fig_history(df, act, seg_of):
    months = ["2025-09", "2025-10", "2025-11", "2025-12", "2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06", "2026-07", "2026-08", "2026-09", "2026-10"]
    a = act[act.sku.isin(df.sku)].copy(); a["m"] = pd.to_datetime(a.month).dt.strftime("%Y-%m"); a["seg"] = a.sku.map(seg_of)
    g = a[a.m.isin(months)].groupby(["seg", "m"]).sales.sum().unstack(0).reindex(months)
    fig = go.Figure()
    for s in g.columns:
        fig.add_scatter(x=months, y=g[s], name=f"{s} actual (Oct 2026 unreliable)", mode="lines+markers", line=dict(color=SEG_COLOR.get(s)))
    for s in ["EV", "IPS", "Solar"]:
        if s in set(df.segment):
            x = df[df.segment == s]
            fig.add_scatter(x=["2026-11", "2026-12"], y=[x["Nov 2026 (F)"].sum(), x.rofo1.sum()],
                            mode="lines+markers", line=dict(dash="dot", color=SEG_COLOR.get(s)), name=f"{s} Nov forecast → Dec ROFO1", showlegend=True)
    fig.update_layout(title="Monthly sales by segment for the reviewed SKUs, with Nov forecast and Dec ROFO1", height=420, yaxis_title="units")
    return fig


def html_table(df, cols, fmt=None):
    fmt = fmt or {}
    head = "".join(f"<th>{c}</th>" for c in cols)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c == "severity":
                cells.append(f"<td><span class='pill' style='background:{SEV_COLOR.get(v, '#999')}'>{v}</span></td>")
            elif isinstance(v, (float, np.floating)):
                cells.append(f"<td>{'' if pd.isna(v) else fmt.get(c, '{:,.0f}').format(v)}</td>")
            else:
                cells.append(f"<td>{'' if pd.isna(v) else v}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<div class='tbl'><table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"


def oct_check(act, r1):
    o = act[pd.to_datetime(act.month).dt.strftime("%Y-%m") == "2026-10"][["sku", "sales"]]
    j = o.merge(r1[pd.to_datetime(r1.month).dt.strftime("%Y-%m") == "2026-10"][["sku", "value"]], on="sku")
    return int((j.sales == j.value).sum()), len(j)


def build(actuals_path, template_path, forecasts, target, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    act, r1, f, seg = load(actuals_path, template_path, forecasts)
    df = review(act, r1, f, target, trend_actual=("2026-09", "2026-10"), trend_forecast=("2026-11",), segments=seg)
    df2 = review(act, r1, f, target, trend_actual=("2026-09",), trend_forecast=("2026-11",), segments=seg)
    al = alerts(df)
    seg_df = segment_totals(df)
    lines = summary(df, al)
    t2 = df2.trend_level.sum(); t1 = df.trend_level.sum(); r = df.rofo1.sum()
    oct_match, oct_total = oct_check(act, r1)
    excl_note = (f"Check: the trend without October (Sep actual + Nov forecast only, {len(df2)} SKUs) is {t2:,.0f}, "
                 f"so ROFO1 is {r / t2 - 1:+.1%} against it, compared with {r / t1 - 1:+.1%} with October included.")

    fig_list = [fig_bars(seg_df), fig_changes(seg_df), fig_scatter(df), fig_gap(df, "gap_units_vs_trend", "Largest unit gaps: ROFO1 against trend"),
                fig_gap(df, "gap_units_vs_forecast", "Largest unit gaps: ROFO1 against forecast"), fig_history(df, act, seg)]
    charts = "".join(f"<div class='card'>{f_.to_html(full_html=False, include_plotlyjs=False)}</div>" for f_ in fig_list)

    sev_counts = al.severity.value_counts() if not al.empty else pd.Series(dtype=int)
    kpi = [("ROFO1 Dec", f"{r:,.0f}", ""), ("vs trend", f"{r / t1 - 1:+.1%}", f"trend {t1:,.0f}"),
           ("vs forecast", f"{r / df.forecast.sum() - 1:+.1%}", f"forecast {df.forecast.sum():,.0f}"),
           ("YoY", f"{r / df.rofo1_last_year.sum() - 1:+.1%}", f"Dec 2025 {df.rofo1_last_year.sum():,.0f}"),
           ("MoM", f"{r / df.prev_month_forecast.sum() - 1:+.1%}", f"Nov forecast {df.prev_month_forecast.sum():,.0f}"),
           ("Alerts", f"{int(sev_counts.get('HIGH', 0))} HIGH", f"{int(sev_counts.get('MEDIUM', 0))} MEDIUM · {int(sev_counts.get('LOW', 0))} LOW")]
    kpis = "".join(f"<div class='kpi'><div class='kl'>{a}</div><div class='kv'>{b}</div><div class='ks'>{c}</div></div>" for a, b, c in kpi)
    seg_tbl = html_table(seg_df.rename(columns={"segment": "Segment", "trend_level": "Trend", "forecast": "Forecast", "rofo1": "ROFO1",
                                                "rofo1_last_year": "Last year", "prev_month_forecast": "Nov forecast"}),
                         ["Segment", "Trend", "Forecast", "ROFO1", "Last year", "Nov forecast", "ROFO1 vs trend", "ROFO1 vs forecast", "ROFO1 YoY",
                          "ROFO1 MoM (vs last month forecast)"],
                         {c: "{:+.1%}" for c in ["ROFO1 vs trend", "ROFO1 vs forecast", "ROFO1 YoY", "ROFO1 MoM (vs last month forecast)"]})
    alert_tbl = html_table(al, ["severity", "sku", "segment", "rofo1", "trend_level", "forecast", "gap_units_vs_trend", "reasons"]) if not al.empty else "<p>No alerts.</p>"
    rev_cols = ["sku", "segment", "Sep 2026 (A)", "Oct 2026 (A)", "Nov 2026 (F)", "trend_level", "yoy_trend", "rofo1", "rofo1_last_year", "yoy_rofo1",
                "prev_month_forecast", "mom_rofo1", "forecast", "mom_forecast", "dev_vs_trend", "dev_vs_forecast", "trend_direction"]
    pct = {c: "{:+.0%}" for c in ["yoy_trend", "yoy_rofo1", "mom_rofo1", "mom_forecast", "dev_vs_trend", "dev_vs_forecast"]}
    full_tbl = html_table(df, rev_cols, pct)
    lines_html = "".join(f"<li>{x}</li>" for x in lines + [excl_note])
    html = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>December ROFO1 review</title><script>{get_plotlyjs()}</script>
<style>
:root{{--bg:#f7f6f2;--card:#fff;--ink:#1b1b19;--mut:#6b6a66;--line:#e4e2dc}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{--bg:#161615;--card:#1f1f1d;--ink:#eceae4;--mut:#9b9a94;--line:#33332f}}}}
:root[data-theme="dark"]{{--bg:#161615;--card:#1f1f1d;--ink:#eceae4;--mut:#9b9a94;--line:#33332f}}
body{{background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,Segoe UI,Arial,sans-serif;margin:0;padding:16px}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:16px;margin:24px 0 8px}} .sub{{color:var(--mut);margin-bottom:12px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}}
.kpi{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}}
.kl{{color:var(--mut);font-size:12px}} .kv{{font-size:20px;font-weight:600}} .ks{{color:var(--mut);font-size:12px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px;margin:10px 0;overflow-x:auto}}
.warn{{background:#fff4e0;color:#5a3d00;border:1px solid #eda100;border-radius:10px;padding:10px 12px;margin:12px 0}}
[data-theme="dark"] .warn{{background:#3a2c0a;color:#ffd98a}}
ul{{padding-left:18px}} li{{margin:4px 0}}
.tbl{{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:10px}}
table{{border-collapse:collapse;width:100%;font-size:12.5px}} th,td{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}
th{{position:sticky;top:0;background:var(--card);color:var(--mut);font-weight:600}}
.pill{{color:#fff;border-radius:999px;padding:2px 8px;font-size:11px;font-weight:600}}
@media (max-width:700px){{body{{padding:12px}} .kv{{font-size:17px}}}}
</style></head><body>
<h1>December 2026 ROFO1 review</h1>
<div class="sub">Trend = Sep 2026 actual, Oct 2026 actual, Nov 2026 forecast · Forecast = system forecast for Dec · {len(df)} SKUs compared</div>
<div class="warn"><b>Data warning:</b> October 2026 in the main history file equals the October ROFO1 for {oct_match} of {oct_total} SKUs. It is probably a plan, not sales, so the trend is partly based on a plan. {excl_note}</div>
<div class="kpis">{kpis}</div>
<h2>Summary</h2><ul>{lines_html}</ul>
<h2>By segment</h2>{seg_tbl}
<h2>Charts</h2>{charts}
<h2>Alerts</h2>{alert_tbl}
<h2>SKU review (all {len(df)} SKUs)</h2>{full_tbl}
</body></html>"""
    html_path = out_dir / "dec_rofo1_review.html"
    html_path.write_text(html, encoding="utf-8")

    xlsx_path = out_dir / "dec_rofo1_review.xlsx"
    with pd.ExcelWriter(xlsx_path) as w:
        pd.DataFrame({"Summary": lines + [excl_note]}).to_excel(w, sheet_name="Summary", index=False)
        seg_df.to_excel(w, sheet_name="Segments", index=False)
        al.to_excel(w, sheet_name="Alerts", index=False)
        df.to_excel(w, sheet_name="SKU_review", index=False)
        df2.to_excel(w, sheet_name="Trend_excl_Oct", index=False)
    return html_path, xlsx_path, lines, excl_note


if __name__ == "__main__":
    from src.config import Settings
    from src.database.repository import Repository, make_engine
    ap = argparse.ArgumentParser()
    ap.add_argument("--actuals", required=True); ap.add_argument("--template", required=True)
    ap.add_argument("--tenant", required=True); ap.add_argument("--target", default="2026-12"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = Settings(); fc = Repository(make_engine(s.database_url), a.tenant).forecasts(); fc["sku"] = fc.sku.astype(str)
    hp, xp, lines, note = build(a.actuals, a.template, fc, a.target, Path(a.out))
    print("\n".join(lines)); print(note); print("written:", hp, xp)
