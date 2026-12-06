"""Order planner for raw materials: projected stock, incoming purchase orders, shortage month, order release date and quantity.

Inputs (one Excel workbook, see write_template):
  Stock        rm_code, on_hand_qty                     - stock on hand at the as-of date (sum of locations)
  Open_PO      rm_code, po_number, qty, receipt_date    - purchase orders not yet received
  Lead_Time    rm_code, lead_time_days, moq             - supplier lead time (days) and minimum order quantity

Method, per raw material, month by month from the as-of month:
  balance(m) = balance(m-1) + incoming POs received in m - requirement(m)      (start = on hand + overdue POs)
  need_by    = first month where balance < 0 (the order must arrive at the start of that month)
  release_by = need_by - lead_time_days
  order_qty  = max(largest shortfall over the horizon, MOQ)   (one order covering the horizon; lot sizing is a later step)
A raw material with no lead time uses DEFAULT_LEAD_DAYS and is marked as such. Without a stock file every requirement shows as
to-buy; the report says so.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook

DEFAULT_LEAD_DAYS = 30
SHEETS = {
    "Stock": ["rm_code", "on_hand_qty"],
    "Open_PO": ["rm_code", "po_number", "qty", "receipt_date"],
    "Lead_Time": ["rm_code", "lead_time_days", "moq"],
}


def write_template(path) -> Path:
    """A blank workbook with the three input sheets and one instruction line per sheet."""
    wb = Workbook(); wb.remove(wb.active)
    notes = {"Stock": "Stock on hand at the as-of date. One row per raw material (sum all locations).",
             "Open_PO": "Purchase orders not yet received. receipt_date = expected arrival (YYYY-MM-DD).",
             "Lead_Time": "Supplier lead time in days and minimum order quantity. Missing = 30 days, MOQ 0."}
    for name, cols in SHEETS.items():
        ws = wb.create_sheet(name); ws.append(cols); ws.append([f"# {notes[name]}"])
    path = Path(path); wb.save(path); return path


def read_supply(path) -> dict:
    """Read the three sheets. Raises ValueError with a clear message on a missing column or a bad value."""
    out = {}
    for name, cols in SHEETS.items():
        df = pd.read_excel(path, sheet_name=name, dtype={"rm_code": str})
        df = df[~df["rm_code"].astype(str).str.startswith("#") & df["rm_code"].notna()]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"{name}: missing column(s) {missing}")
        df = df[cols].copy(); df["rm_code"] = df["rm_code"].astype(str).str.strip()
        for c in cols:
            if c in ("on_hand_qty", "qty", "lead_time_days", "moq"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
                if (df[c] < 0).any():
                    raise ValueError(f"{name}: '{c}' has negative values")
        if "receipt_date" in df.columns:
            df["receipt_date"] = pd.to_datetime(df["receipt_date"], errors="coerce")
            if df["receipt_date"].isna().any():
                raise ValueError(f"{name}: receipt_date has blank or invalid dates")
        out[name] = df.reset_index(drop=True)
    return out


def plan_orders(req: pd.DataFrame, supply: dict | None, as_of, default_lead_days: int = DEFAULT_LEAD_DAYS):
    """req: target_period, rm_code, rm_type, unit, rm_qty, description (from MaterialsInsights.requirements).
    supply: output of read_supply, or None. Returns (plan, balance): one row per raw material and one row per material-month."""
    as_of = pd.Timestamp(as_of).normalize(); m0 = as_of.to_period("M").to_timestamp()
    r = req.copy(); r["rm_code"] = r["rm_code"].astype(str)
    r["month"] = pd.to_datetime(r["target_period"]).dt.to_period("M").dt.to_timestamp()
    r = r[r["month"] >= m0]
    months = sorted(r["month"].unique())
    has_stock = supply is not None and "Stock" in supply
    stock = supply["Stock"].groupby("rm_code")["on_hand_qty"].sum() if has_stock else pd.Series(dtype=float)
    po = supply["Open_PO"].assign(month=lambda d: d["receipt_date"].dt.to_period("M").dt.to_timestamp()) if supply and "Open_PO" in supply else pd.DataFrame(columns=["rm_code", "qty", "month"])
    lt = supply["Lead_Time"].set_index("rm_code") if supply and "Lead_Time" in supply else pd.DataFrame(columns=["lead_time_days", "moq"])

    plan_rows, bal_rows = [], []
    for rm, g in r.groupby("rm_code"):
        meta = g.iloc[0]
        on_hand = float(stock.get(rm, 0.0))
        p = po[po["rm_code"] == rm] if len(po) else po
        overdue = float(p.loc[p["month"] < m0, "qty"].sum()) if len(p) else 0.0
        inc = p[p["month"] >= m0].groupby("month")["qty"].sum().reindex(months, fill_value=0.0) if len(p) else pd.Series(0.0, index=months)
        need = g.groupby("month")["rm_qty"].sum().reindex(months, fill_value=0.0)
        bal, path = on_hand + overdue, []
        for m in months:
            bal = bal + float(inc[m]) - float(need[m]); path.append(bal)
        path = pd.Series(path, index=months)
        if rm in lt.index:
            ld = float(lt.loc[rm, "lead_time_days"]) if pd.notna(lt.loc[rm, "lead_time_days"]) else default_lead_days
            moq = float(lt.loc[rm, "moq"]) if pd.notna(lt.loc[rm, "moq"]) else 0.0
            lead_src = "input" if pd.notna(lt.loc[rm, "lead_time_days"]) else "default"
        else:
            ld, moq, lead_src = float(default_lead_days), 0.0, "default"
        short = path[path < 0]
        if short.empty:
            need_by, release, order_qty, status = None, None, 0.0, "OK: no shortage in horizon"
        else:
            need_by = short.index[0]
            release = need_by - pd.Timedelta(days=ld)
            order_qty = float(max(-path.min(), moq))
            status = (f"OVERDUE: order now (release date {release:%d %b %Y} has passed)" if release < as_of
                      else f"ORDER by {release:%d %b %Y}")
        avg3 = float(need.iloc[:3].mean()) if len(need) else 0.0
        plan_rows.append({"rm_code": rm, "rm_type": meta["rm_type"], "unit": meta["unit"], "description": meta.get("description", ""),
                          "on_hand": on_hand, "overdue_po": overdue, "open_po_qty": float(p.loc[p["month"] >= m0, "qty"].sum()) if len(p) else 0.0,
                          "requirement_horizon": float(need.sum()), "first_shortage_month": need_by,
                          "lead_time_days": ld, "lead_time_source": lead_src, "moq": moq,
                          "release_by": release, "order_qty": order_qty, "status": status,
                          "months_of_cover": (on_hand / avg3) if avg3 > 0 else np.nan, "stock_data": has_stock})
        for m in months:
            bal_rows.append({"rm_code": rm, "month": m, "requirement": float(need[m]), "incoming": float(inc[m]), "projected_balance": float(path[m])})
    plan = pd.DataFrame(plan_rows)
    if not plan.empty:
        order = {"OVERDUE": 0, "ORDER": 1, "OK": 2}
        plan = plan.assign(_o=plan.status.str.split(":").str[0].map(order)).sort_values(["_o", "release_by"]).drop(columns="_o").reset_index(drop=True)
    return plan, pd.DataFrame(bal_rows)
