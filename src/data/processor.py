"""Cleaning, panel construction and SKU lifecycle tagging.

Flow: clean() -> build_panel() -> tag_lifecycle()
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import DataConfig

log = logging.getLogger(__name__)

# Lifecycle labels, in priority order (first match wins)
DISCONTINUED, NEW, INSUFFICIENT, INTERMITTENT, ACTIVE = (
    "DISCONTINUED", "NEW", "INSUFFICIENT_HISTORY", "INTERMITTENT", "ACTIVE")


@dataclass
class CleanResult:
    clean: pd.DataFrame
    rejected: pd.DataFrame
    summary: dict


def clean(df: pd.DataFrame, cfg: DataConfig) -> CleanResult:
    """Standardise types and dates, quarantine bad rows (never crash on them), resolve duplicates."""
    d = df.copy()
    d["_row"] = np.arange(len(d)) + 2  # +2 = Excel row number (header is row 1)
    reason = pd.Series("", index=d.index, dtype=object)

    # dates -> month start
    parsed = pd.to_datetime(d[cfg.date_col], errors="coerce")
    reason[parsed.isna()] = "bad_date"
    d[cfg.date_col] = parsed.dt.to_period("M").dt.to_timestamp()

    # sku code -> clean string (Excel often turns 00123 into 123 or 123.0)
    sku = d[cfg.sku_col].astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    reason[(sku.isna() | (sku == "")) & (reason == "")] = "missing_sku"
    d[cfg.sku_col] = sku

    # numerics
    for c in cfg.value_cols:
        if c not in d.columns:
            continue
        raw = d[c]
        num = pd.to_numeric(raw, errors="coerce")
        bad_text = raw.notna() & num.isna()
        if c == cfg.target_col:
            reason[bad_text & (reason == "")] = "non_numeric_target"
        d[c] = num
        if c == cfg.target_col:
            reason[(num < 0) & (reason == "")] = "negative_target"
    # note: *_MAH columns are derived (units*AH/1e6) and carried through untouched

    rejected = d[reason != ""].assign(reject_reason=reason[reason != ""])
    d = d[reason == ""].copy()

    # negatives in plan columns are not meaningful -> blank them, count it
    neg_plan = 0
    for c in cfg.plan_cols:
        if c in d.columns:
            m = d[c] < 0
            neg_plan += int(m.sum())
            d.loc[m, c] = np.nan

    # duplicates on (month, sku)
    key = [cfg.date_col, cfg.sku_col]
    dup_mask = d.duplicated(key, keep=False)
    n_dup_rows = int(dup_mask.sum())
    if n_dup_rows:
        if cfg.duplicate_policy == "error":
            raise ValueError(f"{n_dup_rows} duplicate (month, SKU) rows and duplicate_policy='error'")
        if cfg.duplicate_policy == "last":
            d = d.drop_duplicates(key, keep="last")
        else:  # sum
            additive = [c for c in d.columns if c in cfg.value_cols or c.endswith("_MAH")]
            d[additive] = d[additive].astype("float64")
            agg = {c: (lambda s: s.sum(min_count=1)) if c in additive else "last"
                   for c in d.columns if c not in key}
            d = d.groupby(key, as_index=False, sort=False).agg(agg)
        log.warning("Resolved %d duplicate rows using policy '%s'", n_dup_rows, cfg.duplicate_policy)

    d = d.drop(columns="_row").sort_values(key).reset_index(drop=True)

    summary = {
        "rows_in": len(df), "rows_clean": len(d), "rows_rejected": len(rejected),
        "reject_reasons": rejected["reject_reason"].value_counts().to_dict() if len(rejected) else {},
        "duplicate_rows_resolved": n_dup_rows, "negative_plan_values_blanked": neg_plan,
    }
    if len(rejected):
        log.warning("Quarantined %d rows: %s", len(rejected), summary["reject_reasons"])

    # one SKU code should have one name
    if cfg.name_col in d.columns:
        multi = d.groupby(cfg.sku_col)[cfg.name_col].nunique()
        if (multi > 1).any():
            summary["skus_with_multiple_names"] = multi[multi > 1].index.tolist()
            log.warning("SKU codes with multiple names: %s", summary["skus_with_multiple_names"])
    return CleanResult(d, rejected, summary)


def build_panel(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Complete monthly grid per SKU.

    Policy: a SKU's series starts at its first positive sale (cfg.start_at_first_sale; else its first row).
    Before that = not launched, no rows. It runs to
    the last month in the file. Missing months inside that window are real zero-sales months and are
    marked `was_missing=True`; blank SALES cells are also treated as 0 (`target_was_blank`).
    """
    t, dt, sk = cfg.target_col, cfg.date_col, cfg.sku_col
    all_months = pd.date_range(df[dt].min(), df[dt].max(), freq=cfg.freq)
    first = df.groupby(sk)[dt].min()
    if cfg.start_at_first_sale:
        # rows before the first positive sale are "not launched yet", not real zero demand
        first_sale = df[df[t] > 0].groupby(sk)[dt].min()
        first = first_sale.reindex(first.index).fillna(first)   # SKUs that never sold keep their first row

    attrs = [c for c in (cfg.name_col, cfg.segment_col, *cfg.extra_cols) if c in df.columns]
    master = df.sort_values(dt).groupby(sk)[attrs].last()

    pieces = []
    for code, start in first.items():
        idx = pd.DataFrame({dt: all_months[all_months >= start]})
        idx[sk] = code
        pieces.append(idx)
    grid = pd.concat(pieces, ignore_index=True)

    keep = [dt, sk, *[c for c in cfg.value_cols if c in df.columns]]
    if cfg.source_col and cfg.source_col in df.columns:
        keep.append(cfg.source_col)
    panel = grid.merge(df[keep], on=[dt, sk], how="left", indicator=True)
    panel["was_missing"] = panel["_merge"] == "left_only"
    panel = panel.drop(columns="_merge")
    panel["target_was_blank"] = panel[t].isna() & ~panel["was_missing"]
    panel[t] = panel[t].fillna(0.0)
    panel = panel.merge(master, left_on=sk, right_index=True, how="left")
    panel["is_provisional"] = panel[dt].dt.strftime("%Y-%m").isin(cfg.provisional_months)
    if cfg.source_col and cfg.source_col in panel.columns:
        # filled (missing) months inherit the dominant source of that calendar month
        month_src = df.groupby(dt)[cfg.source_col].agg(lambda x: x.mode().iloc[0])
        panel[cfg.source_col] = panel[cfg.source_col].fillna(panel[dt].map(month_src))
    return panel.sort_values([sk, dt]).reset_index(drop=True)


def tag_lifecycle(panel: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """One row per SKU with history stats and a lifecycle status. Provisional months are ignored."""
    t, dt, sk = cfg.target_col, cfg.date_col, cfg.sku_col
    p = panel[~panel["is_provisional"]]
    end = p[dt].max()
    rows = []
    for code, g in p.groupby(sk):
        sales = g[t]
        nz = sales[sales > 0]
        first_sale = g.loc[sales > 0, dt].min()
        last_sale = g.loc[sales > 0, dt].max()
        n, n_nz = len(g), len(nz)
        zero_share = float((sales == 0).mean())
        months_since_last = (end.year - last_sale.year) * 12 + end.month - last_sale.month if n_nz else None
        months_since_first = (end.year - first_sale.year) * 12 + end.month - first_sale.month if n_nz else None
        # demand pattern (Syntetos-Boylan): ADI and CV^2 of non-zero sizes
        adi = n / n_nz if n_nz else np.inf
        cv2 = float((nz.std(ddof=0) / nz.mean()) ** 2) if n_nz > 1 else np.nan

        if n_nz == 0 or (months_since_last is not None and months_since_last >= cfg.discontinued_after_months):
            status = DISCONTINUED
        elif months_since_first < cfg.new_sku_months and g[dt].min() > p[dt].min():
            status = NEW
        elif n_nz < cfg.min_history_months:
            status = INSUFFICIENT
        elif zero_share >= cfg.intermittent_zero_share:
            status = INTERMITTENT
        else:
            status = ACTIVE

        if np.isinf(adi) or n_nz < 2:
            pattern = "no_demand" if n_nz == 0 else "insufficient"
        elif adi < 1.32:
            pattern = "smooth" if cv2 < 0.49 else "erratic"
        else:
            pattern = "intermittent" if cv2 < 0.49 else "lumpy"

        rows.append({sk: code, "first_row_month": g[dt].min(), "first_sale_month": first_sale,
                     "last_sale_month": last_sale, "months_in_series": n, "nonzero_months": n_nz,
                     "zero_share": round(zero_share, 3), "mean_nonzero_sales": float(nz.mean()) if n_nz else 0.0,
                     "adi": round(adi, 2) if np.isfinite(adi) else None, "cv2": round(cv2, 2) if pd.notna(cv2) else None,
                     "demand_pattern": pattern, "status": status})
    out = pd.DataFrame(rows)
    names = panel.drop_duplicates(sk).set_index(sk)[[c for c in (cfg.name_col, cfg.segment_col) if c in panel.columns]]
    return out.merge(names, left_on=sk, right_index=True, how="left").sort_values("mean_nonzero_sales", ascending=False).reset_index(drop=True)
