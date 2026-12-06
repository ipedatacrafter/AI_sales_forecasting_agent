import pandas as pd
import pytest

from src.config import DataConfig


@pytest.fixture
def cfg():
    return DataConfig(target_col="SALES", provisional_months=("2026-06",), min_history_months=3, new_sku_months=3,
                      discontinued_after_months=2, intermittent_zero_share=0.3, source_col=None, extra_cols=())


def make(rows):
    """rows: (month, code, sales). Plan columns are added blank."""
    df = pd.DataFrame(rows, columns=["Month", "Code", "SALES"])
    df["SKU"], df["SEGMENT"] = "name", "EV"
    for c in ("S&OP", "ROFO1", "ROFO2", "ROFO3", "Production"):
        df[c] = None
    return df
