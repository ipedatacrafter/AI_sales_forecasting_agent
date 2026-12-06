"""Central configuration. Nothing else in the project hardcodes column names or thresholds."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DataConfig:
    # --- column mapping (change here for a different customer file) ---
    date_col: str = "Month"
    sku_col: str = "Code"
    name_col: str = "SKU"
    segment_col: str = "SEGMENT"
    target_col: str = "sales"  # the actual we forecast (units)
    plan_cols: tuple[str, ...] = ("S&OP", "ROFO1", "ROFO2", "ROFO3", "Production")
    source_col: str | None = None  # optional Actual/Synthetic marker; main file is all real
    sheet: str = "Sales"
    extra_cols: tuple[str, ...] = ("AH",)

    # --- policies ---
    duplicate_policy: Literal["sum", "last", "error"] = "sum"
    start_at_first_sale: bool = True  # zero/blank months before a SKU's first real sale = not launched (dropped)
    freq: str = "MS"  # month start
    provisional_months: tuple[str, ...] = ()  # in-progress months (excluded from lifecycle tagging); empty = none

    # --- lifecycle thresholds (months) ---
    min_history_months: int = 6        # fewer nonzero months than this => INSUFFICIENT_HISTORY
    new_sku_months: int = 6            # first sale within this many months of data end => NEW
    discontinued_after_months: int = 3  # no sales in the last N complete months => DISCONTINUED
    intermittent_zero_share: float = 0.30

    @property
    def value_cols(self) -> list[str]:
        return [self.target_col, *self.plan_cols]


@dataclass(frozen=True)
class Paths:
    raw: Path = PROJECT_ROOT / "data" / "raw"
    processed: Path = PROJECT_ROOT / "data" / "processed"
    main_file: Path = PROJECT_ROOT / "data" / "raw" / "sales_data_main.xlsx"


@dataclass(frozen=True)
class BomSheetSpec:
    """Layout of one raw-material sheet in the BOM workbook. Columns are 0-based positions because the header
    texts are free-form ("SEPERATOR QUANTITY", "QUANTITY", ...). Data always lives in A=component, B=SFG, C=qty."""
    sheet_name: str
    component_type: str
    unit: str
    sfg_desc_col: int | None = None        # optional same-row description columns
    component_desc_col: int | None = None


@dataclass(frozen=True)
class MaterialsConfig:
    # SFG -> FG map workbook: NO header row; A = SFG code, B = SFG description, C = FG code (= sales SKU code)
    map_sheet: str = "battery"
    # BOM workbook: one sheet per raw-material type, spelled exactly as in the factory file
    bom_sheets: tuple[BomSheetSpec, ...] = (
        BomSheetSpec("POLYPROPYLENE", "PP", "kg"),
        BomSheetSpec("GAUNLET", "GAUNTLET", "pcs", sfg_desc_col=7, component_desc_col=8),
        BomSheetSpec("SEPERATOR", "SEPARATOR", "pcs", sfg_desc_col=3, component_desc_col=4),
    )
    # which plan types are also exploded into RM, to compare "RM by model" with "RM by company plan"
    plan_sources: tuple[str, ...] = ("ROFO1",)

    @property
    def required_types(self) -> tuple[str, ...]:
        return tuple(s.component_type for s in self.bom_sheets)


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    paths: Paths = field(default_factory=Paths)
    materials: MaterialsConfig = field(default_factory=MaterialsConfig)


@dataclass(frozen=True)
class Settings:
    """Runtime settings from environment variables (never hardcode secrets)."""
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", f"sqlite:///{PROJECT_ROOT / 'data' / 'app.db'}"))
    store_dir: Path = field(default_factory=lambda: Path(os.getenv("STORE_DIR", str(PROJECT_ROOT / "data" / "store"))))
    forecast_horizon: int = field(default_factory=lambda: int(os.getenv("FORECAST_HORIZON", "6")))
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "20")))
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "anthropic"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "claude-sonnet-5-5"))
    # months whose actuals must not be used to judge accuracy (e.g. Oct 2026 equals ROFO1 on every SKU)
    scoring_exclude_months: tuple[str, ...] = field(default_factory=lambda: tuple(
        m for m in os.getenv("SCORING_EXCLUDE_MONTHS", "2026-10").split(",") if m.strip()))


def setup_logging() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
