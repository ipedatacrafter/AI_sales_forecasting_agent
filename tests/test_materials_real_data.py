"""Contract tests on the company's real BOM files (data/reference/). They pin down facts verified by hand, so an
updated factory file that changes them fails loudly and you decide whether the new file is right. Skipped if absent."""
import pytest

from src.config import PROJECT_ROOT, MaterialsConfig
from src.materials.service import parse_bom_files

REF = PROJECT_ROOT / "data" / "reference"
MAP, BOM = REF / "sfg_fg_map.xlsx", REF / "bom_rm.xlsx"
pytestmark = pytest.mark.skipif(not (MAP.exists() and BOM.exists()), reason="real BOM files not in data/reference/")


@pytest.fixture(scope="module")
def p():
    return parse_bom_files(MAP, BOM, MaterialsConfig())


def test_map_is_complete_one_to_one_and_first_row_kept(p):
    assert len(p.sfg_map) == 82 and p.sfg_map.sfg_code.is_unique and p.sfg_map.fg_code.is_unique
    assert 406921 in set(p.sfg_map.sfg_code)          # RE20-S is in row 1 (no header)


def test_bom_counts_and_units(p):
    assert p.bom.groupby("component_type").size().to_dict() == {"GAUNTLET": 82, "PP": 81, "SEPARATOR": 81}
    assert p.rm_master.groupby("component_type").size().to_dict() == {"GAUNTLET": 12, "PP": 1, "SEPARATOR": 11}
    assert dict(zip(p.rm_master.component_type, p.rm_master.unit)) == {"PP": "kg", "GAUNTLET": "pcs", "SEPARATOR": "pcs"}


def test_only_403203_is_incomplete(p):
    bad = p.sfg_status[~p.sfg_status.bom_complete]
    assert bad.sfg_code.tolist() == [403203] and bad.missing_types.iloc[0] == "PP,SEPARATOR"


def test_re20s_bom(p):
    b = p.bom[p.bom.parent_code == 406921].set_index("component_type")
    assert b.loc["PP", "qty_per"] == 1.128
    assert (b.loc["GAUNTLET", "component_code"], b.loc["GAUNTLET", "qty_per"]) == (201919, 6)
    assert (b.loc["SEPARATOR", "component_code"], b.loc["SEPARATOR", "qty_per"]) == (201827, 12)


def test_possible_duplicate_material_codes_flagged(p):
    msgs = [i.message for i in p.issues.warnings if i.check == "same_description_different_codes"]
    assert any("201820" in m and "201889" in m for m in msgs) and any("202072" in m and "202229" in m for m in msgs)


def test_company_duplicate_codes_merge_cleanly(p):
    """201889 is planned as 201820 and 202229 as 202072 (confirmed by the planner, Nov 2026)."""
    import pandas as pd
    from src.materials.explosion import explode, summarise
    fg_map = p.sfg_map.rename(columns={"fg_code": "fg_sku"})
    demand = pd.DataFrame({"fg_sku": fg_map.fg_sku.astype(str), "target_period": pd.Timestamp("2026-11-01"), "fg_qty": 1.0})
    status, bom = p.sfg_status, p.bom.rename(columns={"parent_code": "sfg_code"})
    plain = summarise(explode(demand, fg_map, bom, status)[0])
    merged = summarise(explode(demand, fg_map, bom, status, {"201889": "201820", "202229": "202072"})[0])
    assert merged.groupby("rm_type").rm_code.nunique().to_dict() == {"GAUNTLET": 11, "PP": 1, "SEPARATOR": 10}
    assert merged.groupby("rm_type").rm_qty.sum().equals(plain.groupby("rm_type").rm_qty.sum())   # totals unchanged
