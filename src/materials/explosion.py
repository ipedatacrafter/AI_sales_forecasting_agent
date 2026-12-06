"""BOM explosion: finished-goods demand -> raw-material requirements.

Pure functions (no database), so the arithmetic is easy to test and reuse:

    FG demand (units) --1:1--> SFG --BOM qty_per--> RM quantity (kg / pcs)

Coverage problems are returned, never hidden: an FG with demand but no BOM, or with an incomplete BOM,
appears in the coverage table so the caller can raise an alert. For an incomplete BOM the lines that DO
exist are still exploded (they are real requirements); the missing types are reported.
"""
from __future__ import annotations

import pandas as pd

LINE_COLUMNS = ["target_period", "fg_sku", "sfg_code", "rm_code", "rm_type", "unit", "fg_qty", "qty_per", "rm_qty"]
COVERAGE_COLUMNS = ["fg_sku", "issue", "fg_qty_total", "months", "detail"]


def explode(demand: pd.DataFrame, fg_map: pd.DataFrame, bom: pd.DataFrame, sfg_status: pd.DataFrame,
            aliases: dict[str, str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Explode FG demand into RM requirements.

    demand     : fg_sku, target_period, fg_qty   (NaN qty = not available -> ignored)
    fg_map     : fg_sku, sfg_code
    bom        : sfg_code, component_code, component_type, qty_per, unit
    sfg_status : sfg_code, bom_complete, missing_types
    aliases    : {old_code: new_code} duplicate material codes; old codes are planned as the new code
    Returns (lines, coverage). Codes are compared as strings.
    """
    d = demand.dropna(subset=["fg_qty"]).copy()
    if (d["fg_qty"] < 0).any():
        bad = d.loc[d["fg_qty"] < 0, "fg_sku"].unique().tolist()
        raise ValueError(f"negative demand cannot be exploded (SKUs {bad})")
    d["fg_sku"] = d["fg_sku"].astype(str)
    fmap = fg_map[["fg_sku", "sfg_code"]].astype(str)
    b = bom[["sfg_code", "component_code", "component_type", "qty_per", "unit"]].copy()
    b["sfg_code"] = b["sfg_code"].astype(str); b["component_code"] = b["component_code"].astype(str)
    if aliases:
        b["component_code"] = b["component_code"].replace({str(k): str(v) for k, v in aliases.items()})

    mapped = d.merge(fmap, on="fg_sku", how="left")
    lines = mapped.dropna(subset=["sfg_code"]).merge(b, on="sfg_code", how="inner")
    lines = lines.rename(columns={"component_code": "rm_code", "component_type": "rm_type"})
    lines["rm_qty"] = lines["fg_qty"] * lines["qty_per"]
    lines = lines[LINE_COLUMNS].sort_values(["target_period", "rm_code", "fg_sku"], ignore_index=True)

    coverage = _coverage(mapped, b, sfg_status)
    return lines, coverage


def _coverage(mapped: pd.DataFrame, bom: pd.DataFrame, sfg_status: pd.DataFrame) -> pd.DataFrame:
    rows = []
    with_demand = mapped[mapped["fg_qty"] > 0]
    status = sfg_status.assign(sfg_code=sfg_status["sfg_code"].astype(str)).set_index("sfg_code")
    for fg, g in with_demand.groupby("fg_sku"):
        total, months = float(g["fg_qty"].sum()), len(g)
        sfg = g["sfg_code"].iloc[0]
        if pd.isna(sfg):
            rows.append({"fg_sku": fg, "issue": "no_bom_mapping", "fg_qty_total": total, "months": months,
                         "detail": "SKU is not in the SFG->FG map: its raw materials are NOT included"})
        elif sfg not in set(bom["sfg_code"]):
            rows.append({"fg_sku": fg, "issue": "no_bom_lines", "fg_qty_total": total, "months": months,
                         "detail": f"SFG {sfg} has no BOM lines: its raw materials are NOT included"})
        elif sfg in status.index and not bool(status.loc[sfg, "bom_complete"]):
            rows.append({"fg_sku": fg, "issue": "incomplete_bom", "fg_qty_total": total, "months": months,
                         "detail": f"SFG {sfg} BOM is missing {status.loc[sfg, 'missing_types']}: those materials are understated"})
    return pd.DataFrame(rows, columns=COVERAGE_COLUMNS)


def summarise(lines: pd.DataFrame) -> pd.DataFrame:
    """Total requirement per RM code and month (the planner's view)."""
    if lines.empty:
        return pd.DataFrame(columns=["target_period", "rm_code", "rm_type", "unit", "rm_qty", "fg_skus"])
    return (lines.groupby(["target_period", "rm_code", "rm_type", "unit"], as_index=False)
            .agg(rm_qty=("rm_qty", "sum"), fg_skus=("fg_sku", "nunique")))
