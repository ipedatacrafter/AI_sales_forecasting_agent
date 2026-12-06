"""Raw-material questions answered from stored data. Shared by the API, the dashboard and the AI analyst's tools,
so every surface shows the same numbers. Nothing is estimated here: everything comes from rm_requirements and the
stored BOM version."""
from __future__ import annotations

from functools import cached_property

import pandas as pd

from src.database.repository import Repository
from src.materials.explosion import summarise
from src.materials.service import FINAL


class MaterialsInsights:
    def __init__(self, repo: Repository):
        self.repo = repo

    # ------------------------------------------------------------------ basics
    @cached_property
    def version_id(self) -> str | None:
        return self.repo.latest_bom_version_id()

    @cached_property
    def lines(self) -> pd.DataFrame:
        df = self.repo.rm_requirements()
        if not df.empty:
            df["target_period"] = pd.to_datetime(df["target_period"])
        return df

    @cached_property
    def rm_master(self) -> pd.DataFrame:
        return self.repo.raw_materials(self.version_id) if self.version_id else pd.DataFrame(columns=["rm_code", "rm_type", "unit", "description"])

    def _describe(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.merge(self.rm_master[["rm_code", "description"]], on="rm_code", how="left")

    # ------------------------------------------------------------------ status
    def status(self) -> dict:
        if self.version_id is None:
            return {"bom_loaded": False, "message": "No BOM uploaded yet. Upload the SFG->FG map and the BOM workbook."}
        versions = self.repo.bom_versions(); v = versions.iloc[-1]
        calc = self.lines.iloc[0][["calc_id", "run_id", "bom_version_id"]].to_dict() if not self.lines.empty else None
        stale = calc is not None and calc["bom_version_id"] != self.version_id
        return {"bom_loaded": True, "bom_version": self.version_id, "uploaded_at": str(v.created_at), "files": [v.map_file, v.bom_file],
                "summary": v.summary, "requirements": calc, "code_aliases": self.repo.alias_map(),
                "requirements_use_older_bom": stale,
                "note": "Requirements were calculated with an older BOM version: recalculate." if stale else None}

    def coverage(self) -> pd.DataFrame:
        """Every forecast SKU and whether its BOM is usable for RM planning."""
        p = self.repo.products()[["sku", "product_name", "category", "status"]]
        if self.version_id is None:
            return p.assign(sfg_code=None, bom_status="no BOM uploaded", missing_types=None)
        fmap = self.repo.fg_sfg_map(self.version_id)
        st = self.repo.bom_sfg_status(self.version_id)[["sfg_code", "bom_complete", "missing_types"]]
        out = p.merge(fmap[["fg_sku", "sfg_code"]], left_on="sku", right_on="fg_sku", how="left").drop(columns="fg_sku")
        out = out.merge(st, on="sfg_code", how="left")
        out["bom_status"] = "complete"
        out.loc[out.sfg_code.isna(), "bom_status"] = "not in SFG->FG map"
        out.loc[out.sfg_code.notna() & (out.bom_complete == False), "bom_status"] = "incomplete"  # noqa: E712 (pandas mask)
        return out.drop(columns="bom_complete")

    # ------------------------------------------------------------------ requirements
    def requirements(self, source: str = FINAL, rm_type: str | None = None) -> pd.DataFrame:
        """Total RM need per code and month (long format)."""
        if self.lines.empty:
            return pd.DataFrame(columns=["target_period", "rm_code", "rm_type", "unit", "rm_qty", "fg_skus", "description"])
        d = self.lines[self.lines.source == source]
        if rm_type:
            d = d[d.rm_type == rm_type.upper()]
        return self._describe(summarise(d))

    def requirements_wide(self, source: str = FINAL, rm_type: str | None = None) -> pd.DataFrame:
        """One row per RM code, one column per month: the planner's sheet."""
        r = self.requirements(source, rm_type)
        if r.empty:
            return r
        # pivot_table silently drops rows whose index has NaN, and PP has no description in the factory file
        r = r.assign(month=r.target_period.dt.strftime("%Y-%m"), description=r.description.fillna(""))
        wide = r.pivot_table(index=["rm_type", "rm_code", "description", "unit"], columns="month", values="rm_qty", aggfunc="sum", fill_value=0)
        wide["total"] = wide.sum(axis=1)
        return wide.reset_index().sort_values(["rm_type", "total"], ascending=[True, False], ignore_index=True)

    def plan_vs_forecast(self, plan_source: str = "ROFO1") -> pd.DataFrame:
        """RM needed by the system forecast vs by a company plan, compared on the SAME FG-months
        (a plan only exists for some SKUs/months; comparing unequal sets would be meaningless)."""
        if self.lines.empty:
            return pd.DataFrame()
        plan = self.lines[self.lines.source == plan_source]
        if plan.empty:
            return pd.DataFrame()
        keys = plan[["fg_sku", "target_period"]].drop_duplicates()
        fc = self.lines[self.lines.source == FINAL].merge(keys, on=["fg_sku", "target_period"], how="inner")
        a = summarise(fc).rename(columns={"rm_qty": "forecast_rm_qty"})
        b = summarise(plan).rename(columns={"rm_qty": "plan_rm_qty"})
        out = a.merge(b, on=["target_period", "rm_code", "rm_type", "unit"], how="outer", suffixes=("_fc", "_plan")).fillna(
            {"forecast_rm_qty": 0.0, "plan_rm_qty": 0.0})
        out["difference"] = out.plan_rm_qty - out.forecast_rm_qty
        out["plan_vs_forecast_pct"] = out.difference / out.forecast_rm_qty.where(out.forecast_rm_qty > 0)
        return self._describe(out[["target_period", "rm_code", "rm_type", "unit", "forecast_rm_qty", "plan_rm_qty", "difference", "plan_vs_forecast_pct"]])

    def drivers(self, rm_code: str, source: str = FINAL, month: str | None = None) -> pd.DataFrame:
        """Which finished goods create the demand for one raw material."""
        d = self.lines[(self.lines.source == source) & (self.lines.rm_code == str(rm_code))]
        if d.empty:
            raise KeyError(f"raw material '{rm_code}' has no requirements in the latest calculation")
        if month:
            d = d[d.target_period.dt.strftime("%Y-%m") == month]
        names = dict(zip(self.repo.products().sku, self.repo.products().product_name))
        g = d.groupby(["fg_sku", "sfg_code", "qty_per"], as_index=False).agg(fg_qty=("fg_qty", "sum"), rm_qty=("rm_qty", "sum"))
        g["product_name"] = g.fg_sku.map(names)
        g["share"] = g.rm_qty / g.rm_qty.sum() if g.rm_qty.sum() > 0 else 0.0
        return g.sort_values("rm_qty", ascending=False, ignore_index=True)

    def bom_for_sku(self, sku: str) -> dict:
        if self.version_id is None:
            raise KeyError("no BOM uploaded yet")
        fmap = self.repo.fg_sfg_map(self.version_id)
        row = fmap[fmap.fg_sku == str(sku)]
        if row.empty:
            raise KeyError(f"SKU '{sku}' not found in the SFG->FG map (no BOM)")
        sfg = row.iloc[0].sfg_code
        lines = self.repo.bom_lines(self.version_id)
        lines = lines[lines.sfg_code == sfg].rename(columns={"component_code": "rm_code", "component_type": "rm_type"})
        st = self.repo.bom_sfg_status(self.version_id).set_index("sfg_code")
        complete = bool(st.loc[sfg, "bom_complete"]) if sfg in st.index else False
        al = self.repo.alias_map()
        lines = lines.assign(planned_as=lines.rm_code.map(lambda c: al.get(c, c)))
        return {"fg_sku": str(sku), "sfg_code": sfg, "sfg_description": row.iloc[0].sfg_description, "bom_complete": complete,
                "missing_types": st.loc[sfg, "missing_types"] if sfg in st.index else None,
                "lines": self._describe(lines[["rm_code", "planned_as", "rm_type", "qty_per", "unit"]]), "bom_version": self.version_id}
