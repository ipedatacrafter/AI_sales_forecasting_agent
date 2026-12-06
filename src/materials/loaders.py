"""Load the factory's reference Excel files into tidy tables.

Each loader returns (clean_table, issue_log). Rows that cannot be used are left out
of the clean table AND recorded as an ERROR issue, so nothing disappears silently.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import BomSheetSpec
from src.materials.issues import Issue, IssueLog, Severity
from src.materials.parsing import is_blank, parse_code, parse_quantity, parse_text

logger = logging.getLogger(__name__)

MAP_COLUMNS = ["sfg_code", "sfg_description", "fg_code", "excel_row"]
BOM_COLUMNS = [
    "parent_code",
    "component_code",
    "component_type",
    "qty_per",
    "unit",
    "source_sheet",
    "excel_row",
]
DESC_COLUMNS = ["component_code", "component_type", "unit", "description", "source_sheet", "excel_row"]
SFG_DESC_COLUMNS = ["sfg_code", "description", "source_sheet", "excel_row"]


def _read_raw_sheet(path: Path, sheet: str) -> pd.DataFrame:
    """Read a sheet with no header interpretation, keeping every cell as-is."""
    if not path.exists():
        raise FileNotFoundError(f"Reference file not found: {path}")
    try:
        raw = pd.read_excel(path, sheet_name=sheet, header=None, dtype=object, engine="openpyxl")
    except ValueError as exc:  # pandas raises ValueError for a missing sheet name
        raise ValueError(f"Sheet {sheet!r} not found in {path.name}: {exc}") from exc
    return raw.astype(object).where(raw.notna(), None)


# --------------------------------------------------------------------------- SFG -> FG map


def load_sfg_fg_map(path: Path, sheet: str) -> tuple[pd.DataFrame, IssueLog]:
    """Load the SFG -> FG mapping.

    Expected layout: col A = SFG code, col B = SFG description, col C = FG code.
    The factory file has NO header row; if a header is ever added we detect it
    (non-numeric first cell) and skip it explicitly, with a log message.
    Columns D onward are ignored (they contain a stale side copy).
    """
    log = IssueLog()
    source = f"{path.name}:{sheet}"
    raw = _read_raw_sheet(path, sheet)
    if raw.shape[1] < 3:
        raise ValueError(f"{source}: expected at least 3 columns (A-C), found {raw.shape[1]}")

    start = 0
    if not raw.empty:
        try:
            parse_code(raw.iat[0, 0])
        except ValueError:
            logger.info("%s: first row looks like a header (%r); skipping it", source, raw.iat[0, 0])
            start = 1

    records: list[dict[str, object]] = []
    for idx in range(start, len(raw)):
        excel_row = idx + 1
        sfg_raw, desc_raw, fg_raw = raw.iat[idx, 0], raw.iat[idx, 1], raw.iat[idx, 2]
        if all(is_blank(v) for v in (sfg_raw, desc_raw, fg_raw)):
            continue  # fully blank row in A-C

        try:
            sfg = parse_code(sfg_raw)
            fg = parse_code(fg_raw)
        except ValueError as exc:
            log.add(Issue(Severity.ERROR, source, "invalid_code", str(exc), excel_row))
            continue

        if sfg is None or fg is None:
            missing = "SFG code" if sfg is None else "FG code"
            log.add(Issue(Severity.ERROR, source, "missing_code", f"Missing {missing}", excel_row, sfg))
            continue

        desc = parse_text(desc_raw)
        if desc is None:
            log.add(
                Issue(Severity.WARNING, source, "missing_description", "SFG description is blank", excel_row, sfg)
            )
        records.append({"sfg_code": sfg, "sfg_description": desc, "fg_code": fg, "excel_row": excel_row})

    table = pd.DataFrame(records, columns=MAP_COLUMNS)

    # 1 FG = 1 SFG is a business rule: any duplicate on either side is ambiguous -> ERROR, drop all copies.
    for col, label in (("sfg_code", "SFG"), ("fg_code", "FG")):
        dup_mask = table[col].duplicated(keep=False)
        for _, row in table[dup_mask].iterrows():
            log.add(
                Issue(
                    Severity.ERROR,
                    source,
                    f"duplicate_{label.lower()}",
                    f"{label} code {row[col]} appears more than once; mapping is ambiguous",
                    int(row["excel_row"]),
                    int(row["sfg_code"]),
                )
            )
        table = table[~dup_mask]

    logger.info("%s: loaded %d mapping rows (%d issues)", source, len(table), len(log.issues))
    return table.reset_index(drop=True), log


# --------------------------------------------------------------------------- BOM


@dataclass
class BomLoadResult:
    bom: pd.DataFrame  # tidy BOM, valid rows only
    component_descriptions: pd.DataFrame  # descriptions seen per component row
    sfg_descriptions: pd.DataFrame  # SFG descriptions found in BOM sheets (for cross-checks)
    issues: IssueLog


def _load_bom_sheet(path: Path, spec: BomSheetSpec) -> BomLoadResult:
    """Load one component sheet. Uses ONLY columns A-C for BOM data (A=component, B=SFG, C=qty)."""
    log = IssueLog()
    source = f"{path.name}:{spec.sheet_name}"
    raw = _read_raw_sheet(path, spec.sheet_name)
    if raw.shape[1] < 3:
        raise ValueError(f"{source}: expected at least 3 columns (A-C), found {raw.shape[1]}")
    logger.info("%s: header row = %s", source, list(raw.iloc[0, :3]) if len(raw) else [])

    def cell(idx: int, col: int | None) -> object:
        if col is None or col >= raw.shape[1]:
            return None
        return raw.iat[idx, col]

    bom_rows: list[dict[str, object]] = []
    desc_rows: list[dict[str, object]] = []
    sfg_desc_rows: list[dict[str, object]] = []

    for idx in range(1, len(raw)):  # row 0 is the header
        excel_row = idx + 1
        comp_raw, sfg_raw, qty_raw = cell(idx, 0), cell(idx, 1), cell(idx, 2)
        if all(is_blank(v) for v in (comp_raw, sfg_raw, qty_raw)):
            continue  # blank in A-C (side columns may still hold notes; they are ignored)

        try:
            comp = parse_code(comp_raw)
            sfg = parse_code(sfg_raw)
            qty = parse_quantity(qty_raw)
        except ValueError as exc:
            log.add(Issue(Severity.ERROR, source, "invalid_value", str(exc), excel_row))
            continue

        problems: list[tuple[str, str]] = []
        if sfg is None:
            problems.append(("missing_sfg_code", "Missing SFG code"))
        if comp is None:
            problems.append(("missing_component_code", f"Missing {spec.component_type} code"))
        if qty is None:
            problems.append(("missing_quantity", "Missing quantity"))
        elif qty <= 0:
            problems.append(("non_positive_quantity", f"Quantity must be > 0, got {qty:g}"))
        for check, message in problems:
            log.add(Issue(Severity.ERROR, source, check, message, excel_row, sfg, comp))
        if problems:
            continue

        bom_rows.append(
            {
                "parent_code": sfg,
                "component_code": comp,
                "component_type": spec.component_type,
                # Excel stores 1.663 as 1.6629999999999998; 6 decimals removes the float noise
                # without changing any real BOM quantity.
                "qty_per": round(qty, 6),
                "unit": spec.unit,
                "source_sheet": spec.sheet_name,
                "excel_row": excel_row,
            }
        )

        comp_desc = parse_text(cell(idx, spec.component_desc_col))
        sfg_desc = parse_text(cell(idx, spec.sfg_desc_col))
        if spec.component_desc_col is not None:
            if comp_desc is None:
                log.add(
                    Issue(
                        Severity.WARNING,
                        source,
                        "missing_description",
                        f"{spec.component_type} description is blank on this row",
                        excel_row,
                        sfg,
                        comp,
                    )
                )
            else:
                desc_rows.append(
                    {
                        "component_code": comp,
                        "component_type": spec.component_type,
                        "unit": spec.unit,
                        "description": comp_desc,
                        "source_sheet": spec.sheet_name,
                        "excel_row": excel_row,
                    }
                )
        if sfg_desc is not None:
            sfg_desc_rows.append(
                {"sfg_code": sfg, "description": sfg_desc, "source_sheet": spec.sheet_name, "excel_row": excel_row}
            )

    bom = pd.DataFrame(bom_rows, columns=BOM_COLUMNS)

    # Exact duplicate (SFG, component) lines would double-count material -> ERROR, drop all copies.
    dup_mask = bom.duplicated(subset=["parent_code", "component_code"], keep=False)
    for _, row in bom[dup_mask].iterrows():
        log.add(
            Issue(
                Severity.ERROR,
                source,
                "duplicate_bom_line",
                f"SFG {row['parent_code']} lists component {row['component_code']} more than once",
                int(row["excel_row"]),
                int(row["parent_code"]),
                int(row["component_code"]),
            )
        )
    bom = bom[~dup_mask].reset_index(drop=True)

    logger.info("%s: %d valid BOM lines (%d issues)", source, len(bom), len(log.issues))
    return BomLoadResult(
        bom=bom,
        component_descriptions=pd.DataFrame(desc_rows, columns=DESC_COLUMNS),
        sfg_descriptions=pd.DataFrame(sfg_desc_rows, columns=SFG_DESC_COLUMNS),
        issues=log,
    )


def load_bom(path: Path, specs: tuple[BomSheetSpec, ...]) -> BomLoadResult:
    """Load all component sheets and stack them into one tidy BOM table."""
    results = [_load_bom_sheet(path, spec) for spec in specs]
    log = IssueLog()
    for r in results:
        log.extend(r.issues)
    return BomLoadResult(
        bom=pd.concat([r.bom for r in results], ignore_index=True),
        component_descriptions=pd.concat([r.component_descriptions for r in results], ignore_index=True),
        sfg_descriptions=pd.concat([r.sfg_descriptions for r in results], ignore_index=True),
        issues=log,
    )
