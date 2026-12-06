"""Schema-level validation. Fatal problems stop the pipeline; row-level problems are handled in processor."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.config import DataConfig


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)    # fatal
    warnings: list[str] = field(default_factory=list)  # pipeline continues
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "stats": self.stats}


def validate_schema(df: pd.DataFrame, cfg: DataConfig) -> ValidationReport:
    rep = ValidationReport()
    if df is None or df.empty:
        rep.errors.append("File contains no rows.")
        return rep

    required = [cfg.date_col, cfg.sku_col, cfg.target_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        rep.errors.append(f"Missing required column(s): {missing}. Found: {list(df.columns)}")
        return rep

    for c in (*cfg.plan_cols, cfg.name_col, cfg.segment_col):
        if c and c not in df.columns:
            rep.warnings.append(f"Optional column '{c}' not found; related features disabled.")

    dates = pd.to_datetime(df[cfg.date_col], errors="coerce")
    if dates.notna().sum() == 0:
        rep.errors.append(f"No parseable dates in '{cfg.date_col}'.")
        return rep

    rep.stats.update(
        rows=len(df),
        skus=int(df[cfg.sku_col].nunique()),
        date_min=str(dates.min().date()),
        date_max=str(dates.max().date()),
    )
    return rep
