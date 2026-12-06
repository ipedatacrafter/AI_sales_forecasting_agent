"""Phase 1 pipeline: raw file -> validated, cleaned, complete monthly panel + SKU lifecycle table."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import Config, setup_logging
from src.data.loader import load_sales
from src.data.processor import build_panel, clean, tag_lifecycle
from src.data.validator import validate_schema

log = logging.getLogger(__name__)


class PipelineError(Exception):
    """Fatal data problem; message is safe to show to the user."""


@dataclass
class DataPipelineResult:
    panel: pd.DataFrame
    lifecycle: pd.DataFrame
    rejected: pd.DataFrame
    report: dict


def run_data_pipeline(path: str | Path, cfg: Config | None = None, write: bool = True,
                      sheet: str | int | None = None) -> DataPipelineResult:
    cfg = cfg or Config()
    raw = load_sales(path, sheet=cfg.data.sheet if sheet is None else sheet)

    val = validate_schema(raw, cfg.data)
    if not val.ok:
        raise PipelineError("; ".join(val.errors))

    cres = clean(raw, cfg.data)
    if cres.clean.empty:
        raise PipelineError("No valid rows left after cleaning.")
    panel = build_panel(cres.clean, cfg.data)
    life = tag_lifecycle(panel, cfg.data)

    report = {
        "file": Path(path).name,
        "validation": val.to_dict(),
        "cleaning": cres.summary,
        "panel": {"rows": len(panel), "skus": int(panel[cfg.data.sku_col].nunique()),
                  "filled_missing_months": int(panel["was_missing"].sum()),
                  "blank_target_cells": int(panel["target_was_blank"].sum())},
        "lifecycle_counts": life["status"].value_counts().to_dict(),
        "demand_patterns": life["demand_pattern"].value_counts().to_dict(),
    }
    if write:
        out = cfg.paths.processed
        out.mkdir(parents=True, exist_ok=True)
        panel.to_csv(out / "sales_panel.csv", index=False)
        life.to_csv(out / "sku_lifecycle.csv", index=False)
        cres.rejected.to_csv(out / "rejected_rows.csv", index=False)
        (out / "data_report.json").write_text(json.dumps(report, indent=2, default=str))
        log.info("Wrote outputs to %s", out)
    return DataPipelineResult(panel, life, cres.rejected, report)


if __name__ == "__main__":
    import sys
    setup_logging()
    f = sys.argv[1] if len(sys.argv) > 1 else str(Config().paths.main_file)
    res = run_data_pipeline(f)
    print(json.dumps(res.report, indent=2, default=str))
