from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Config, DataConfig, Paths
from src.data.loader import DataLoadError, load_sales
from src.data.processor import ACTIVE, DISCONTINUED, INSUFFICIENT, INTERMITTENT, NEW, build_panel, clean, tag_lifecycle
from src.data.validator import validate_schema
from src.pipeline.data_pipeline import PipelineError, run_data_pipeline
from tests.conftest import make

M = lambda s: pd.Timestamp(s)


# ---------- loader ----------
def test_loader_missing_file():
    with pytest.raises(DataLoadError):
        load_sales("nope.xlsx")


def test_loader_unsupported_type(tmp_path):
    f = tmp_path / "a.txt"; f.write_text("x")
    with pytest.raises(DataLoadError):
        load_sales(f)


def test_loader_csv_strips_headers(tmp_path):
    f = tmp_path / "a.csv"; f.write_text(" Month ,Code,SALES\n2026-01-01,1,5\n")
    assert list(load_sales(f).columns) == ["Month", "Code", "SALES"]


# ---------- validator ----------
def test_validator_missing_required_column(cfg):
    rep = validate_schema(pd.DataFrame({"Month": ["2026-01-01"], "Code": [1]}), cfg)
    assert not rep.ok and "SALES" in rep.errors[0]


def test_validator_empty(cfg):
    assert not validate_schema(pd.DataFrame(), cfg).ok


def test_validator_no_parseable_dates(cfg):
    assert not validate_schema(make([("garbage", 1, 5)]), cfg).ok


# ---------- date parsing ----------
def test_dates_standardised_to_month_start(cfg):
    res = clean(make([("2026-01-17", 1, 5), ("2026-02-28", 1, 6)]), cfg)
    assert list(res.clean["Month"]) == [M("2026-01-01"), M("2026-02-01")]


def test_bad_date_rows_are_quarantined_not_fatal(cfg):
    res = clean(make([("2026-01-01", 1, 5), ("not a date", 1, 6)]), cfg)
    assert len(res.clean) == 1 and res.rejected["reject_reason"].iloc[0] == "bad_date"


# ---------- SKU validation ----------
def test_sku_float_codes_normalised(cfg):
    res = clean(make([("2026-01-01", 123.0, 5)]), cfg)
    assert res.clean["Code"].iloc[0] == "123"


def test_missing_sku_quarantined(cfg):
    res = clean(make([("2026-01-01", None, 5), ("2026-01-01", 2, 5)]), cfg)
    assert res.rejected["reject_reason"].tolist() == ["missing_sku"] and len(res.clean) == 1


# ---------- numeric handling ----------
def test_negative_and_text_sales_quarantined(cfg):
    res = clean(make([("2026-01-01", 1, -5), ("2026-02-01", 1, "abc"), ("2026-03-01", 1, 7)]), cfg)
    assert sorted(res.rejected["reject_reason"]) == ["negative_target", "non_numeric_target"]
    assert len(res.clean) == 1


def test_negative_plan_value_blanked(cfg):
    df = make([("2026-01-01", 1, 5)]); df["S&OP"] = -3
    res = clean(df, cfg)
    assert pd.isna(res.clean["S&OP"].iloc[0]) and res.summary["negative_plan_values_blanked"] == 1


# ---------- duplicates ----------
def test_duplicates_summed(cfg):
    res = clean(make([("2026-01-05", 1, 5), ("2026-01-20", 1, 7)]), cfg)
    assert len(res.clean) == 1 and res.clean["SALES"].iloc[0] == 12 and res.summary["duplicate_rows_resolved"] == 2


def test_duplicates_last_policy():
    c = DataConfig(target_col="SALES", duplicate_policy="last", source_col=None, extra_cols=())
    res = clean(make([("2026-01-05", 1, 5), ("2026-01-20", 1, 7)]), c)
    assert res.clean["SALES"].iloc[0] == 7


def test_duplicates_error_policy():
    c = DataConfig(target_col="SALES", duplicate_policy="error", source_col=None, extra_cols=())
    with pytest.raises(ValueError):
        clean(make([("2026-01-05", 1, 5), ("2026-01-20", 1, 7)]), c)


# ---------- missing periods / panel ----------
def test_panel_fills_gap_with_zero_and_flags(cfg):
    df = clean(make([("2026-01-01", 1, 5), ("2026-04-01", 1, 9)]), cfg).clean
    p = build_panel(df, cfg)
    assert list(p["SALES"]) == [5, 0, 0, 9]
    assert list(p["was_missing"]) == [False, True, True, False]


def test_panel_does_not_invent_months_before_launch(cfg):
    df = clean(make([("2026-01-01", 1, 5), ("2026-02-01", 1, 5), ("2026-03-01", 2, 4)]), cfg).clean
    p = build_panel(df, cfg)
    assert p[p.Code == "2"]["Month"].min() == M("2026-03-01")


def test_leading_zero_and_blank_months_are_not_history(cfg):
    df = clean(make([("2026-01-01", 1, 0), ("2026-02-01", 1, None), ("2026-03-01", 1, 7), ("2026-04-01", 1, 0)]), cfg).clean
    p = build_panel(df, cfg)
    assert p["Month"].min() == M("2026-03-01") and p["SALES"].tolist() == [7, 0]     # zeros AFTER launch stay


def test_sku_that_never_sold_keeps_its_rows(cfg):
    df = clean(make([("2026-01-01", 1, 0), ("2026-02-01", 1, 0), ("2026-01-01", 2, 5), ("2026-02-01", 2, 5)]), cfg).clean
    p = build_panel(df, cfg)
    assert len(p[p.Code == "1"]) == 2


def test_panel_extends_to_global_end_for_stopped_sku(cfg):
    df = clean(make([("2026-01-01", 1, 5), ("2026-04-01", 2, 4)]), cfg).clean
    p = build_panel(df, cfg)
    assert p[p.Code == "1"]["Month"].max() == M("2026-04-01")


def test_blank_target_treated_as_zero_but_flagged(cfg):
    df = make([("2026-01-01", 1, 5), ("2026-02-01", 1, None)])
    p = build_panel(clean(df, cfg).clean, cfg)
    assert p["SALES"].tolist() == [5, 0] and p["target_was_blank"].tolist() == [False, True]


def test_provisional_month_flagged(cfg):
    p = build_panel(clean(make([("2026-05-01", 1, 5), ("2026-06-01", 1, 5)]), cfg).clean, cfg)
    assert p["is_provisional"].tolist() == [False, True]


# ---------- lifecycle ----------
def _life(rows, cfg):
    return tag_lifecycle(build_panel(clean(make(rows), cfg).clean, cfg), cfg).set_index("Code")["status"].to_dict()


def test_lifecycle_statuses(cfg):
    months = pd.date_range("2025-01-01", "2025-12-01", freq="MS")
    rows = [(m, "act", 10) for m in months]                                     # steady
    rows += [(m, "disc", 10 if m <= M("2025-06-01") else 0) for m in months]    # stopped
    rows += [(m, "int", 10 if i % 2 == 0 else 0) for i, m in enumerate(months)]  # 50% zeros
    rows += [(m, "new", 10) for m in months[-2:]]                              # launched late
    rows += [(m, "few", 10 if i in (0, 11) else 0) for i, m in enumerate(months)]
    s = _life(rows, cfg)
    assert s["act"] == ACTIVE and s["disc"] == DISCONTINUED and s["int"] == INTERMITTENT
    assert s["new"] == NEW and s["few"] in (INSUFFICIENT, INTERMITTENT)


def test_lifecycle_ignores_provisional_month(cfg):
    # sold every month until May; June (provisional) has nothing -> must not look discontinued by itself
    months = pd.date_range("2026-01-01", "2026-06-01", freq="MS")
    rows = [(m, "a", 10) for m in months[:-1]] + [(M("2026-06-01"), "b", 3)]
    p = build_panel(clean(make(rows), cfg).clean, cfg)
    assert tag_lifecycle(p, cfg).set_index("Code").loc["a", "status"] == ACTIVE


# ---------- end to end ----------
def test_pipeline_rejects_bad_schema(tmp_path):
    f = tmp_path / "bad.csv"; f.write_text("a,b\n1,2\n")
    with pytest.raises(PipelineError):
        run_data_pipeline(f, Config(data=DataConfig(target_col="SALES", plan_cols=(), extra_cols=()), paths=Paths(processed=tmp_path)), write=False)


def test_pipeline_survives_bad_rows(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("Month,Code,SALES\n2026-01-01,1,5\nbad,1,6\n2026-02-01,1,-1\n2026-02-01,1,7\n")
    res = run_data_pipeline(f, Config(data=DataConfig(target_col="SALES", plan_cols=(), extra_cols=()), paths=Paths(processed=tmp_path)), write=True)
    assert len(res.rejected) == 2 and (tmp_path / "sales_panel.csv").exists()


REAL = Path(__file__).resolve().parents[1] / "data/raw/sales_data_main.xlsx"


@pytest.mark.skipif(not REAL.exists(), reason="real dataset not present")
def test_real_dataset_invariants(tmp_path):
    res = run_data_pipeline(REAL, Config(paths=Paths(processed=tmp_path)))
    p = res.panel
    assert res.rejected.empty
    assert not p.duplicated(["Month", "Code"]).any()
    assert (p["sales"] >= 0).all() and p["sales"].notna().all()
    assert p["Month"].min() == M("2024-01-01") and p["Month"].max() == M("2026-10-01")
    assert p["Code"].nunique() == 42
    # panel contiguous per SKU
    assert p.groupby("Code")["Month"].apply(lambda s: s.is_monotonic_increasing and (s.diff().dropna().dt.days.between(28, 31)).all()).all()
    # real actuals preserved exactly: raw total == panel total on non-filled rows
    raw = pd.read_excel(REAL, sheet_name="Sales")
    assert p[~p.was_missing]["sales"].sum() == raw["sales"].sum()
    assert set(res.lifecycle["status"]) <= {ACTIVE, DISCONTINUED, NEW, INSUFFICIENT, INTERMITTENT}
