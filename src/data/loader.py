"""Read a raw sales file (CSV or Excel) into a DataFrame. No cleaning happens here."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


class DataLoadError(Exception):
    """The file could not be read as tabular data."""


def load_sales(path: str | Path, sheet: str | int | None = 0) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise DataLoadError(f"File not found: {p}")
    suffix = p.suffix.lower()
    try:
        if suffix in {".xlsx", ".xlsm", ".xls"}:
            df = pd.read_excel(p, sheet_name=sheet)
        elif suffix == ".csv":
            df = pd.read_csv(p)
        else:
            raise DataLoadError(f"Unsupported file type '{suffix}'. Use .csv or .xlsx")
    except DataLoadError:
        raise
    except Exception as exc:  # corrupt file, wrong sheet, ...
        raise DataLoadError(f"Could not read {p.name}: {exc}") from exc
    df.columns = [str(c).strip() for c in df.columns]
    log.info("Loaded %s: %d rows x %d columns", p.name, *df.shape)
    return df
