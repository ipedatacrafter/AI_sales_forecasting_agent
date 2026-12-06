"""BOM is linked to the company's sales: problems on an SFG whose finished product is not sold here are warnings."""
import pandas as pd

from src.materials.issues import Issue, IssueLog, Severity
from src.materials.service import ParsedBom, scope_to_company


def _parsed():
    sfg_map = pd.DataFrame({"sfg_code": ["403203", "400001"], "fg_code": ["706986", "711111"]})
    log = IssueLog()
    log.add(Issue(Severity.ERROR, "bom", "missing_component_type", "SFG 403203 has no valid PP line in the BOM", None, 403203))
    log.add(Issue(Severity.ERROR, "bom", "missing_component_type", "SFG 400001 has no valid PP line in the BOM", None, 400001))
    return ParsedBom(sfg_map, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), log)


def test_unsold_finished_product_becomes_warning_and_sold_stays_error():
    out = scope_to_company(_parsed(), active_fg={"711111"})          # 706986 not sold here, 711111 sold
    sev = {i.sfg_code: i.severity for i in out.issues.issues}
    assert sev[403203] is Severity.WARNING
    assert sev[400001] is Severity.ERROR
    assert "skipped" in out.issues.warnings[0].message


def test_nothing_changes_when_all_products_are_sold():
    out = scope_to_company(_parsed(), active_fg={"706986", "711111"})
    assert len(out.issues.errors) == 2
