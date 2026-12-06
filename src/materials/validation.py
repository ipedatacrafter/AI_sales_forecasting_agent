"""Cross-file checks and the derived reference tables (RM master, per-SFG BOM status).

Single-sheet problems are caught in loaders.py. Here we check that the files agree
with each other, e.g. every SFG has all required component types.
"""

from __future__ import annotations

import re

import pandas as pd

from src.materials.issues import Issue, IssueLog, Severity

CROSS_SOURCE = "cross-check"


def _normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def check_bom_parents_mapped(bom: pd.DataFrame, sfg_map: pd.DataFrame) -> IssueLog:
    """Every SFG used in the BOM must exist in the SFG -> FG map."""
    log = IssueLog()
    unmapped = sorted(set(bom["parent_code"]) - set(sfg_map["sfg_code"]))
    for sfg in unmapped:
        log.add(
            Issue(
                Severity.ERROR,
                CROSS_SOURCE,
                "sfg_not_in_map",
                f"SFG {sfg} is in the BOM but has no FG mapping",
                sfg_code=int(sfg),
            )
        )
    return log


def check_component_coverage(
    bom: pd.DataFrame, sfg_map: pd.DataFrame, required_types: tuple[str, ...]
) -> IssueLog:
    """Every mapped SFG must have at least one line for each required component type."""
    log = IssueLog()
    present = bom.groupby("parent_code")["component_type"].agg(set).to_dict()
    for sfg in sfg_map["sfg_code"]:
        missing = [t for t in required_types if t not in present.get(sfg, set())]
        for comp_type in missing:
            log.add(
                Issue(
                    Severity.ERROR,
                    CROSS_SOURCE,
                    "missing_component_type",
                    f"SFG {sfg} has no valid {comp_type} line in the BOM",
                    sfg_code=int(sfg),
                )
            )
    return log


def check_component_consistency(bom: pd.DataFrame, descriptions: pd.DataFrame) -> IssueLog:
    """A component code must always have the same type and unit; descriptions should agree."""
    log = IssueLog()
    for code, group in bom.groupby("component_code"):
        types = sorted(group["component_type"].unique())
        units = sorted(group["unit"].unique())
        if len(types) > 1 or len(units) > 1:
            log.add(
                Issue(
                    Severity.ERROR,
                    CROSS_SOURCE,
                    "inconsistent_component",
                    f"Component {code} appears with types {types} and units {units}",
                    component_code=int(code),
                )
            )
    if not descriptions.empty:
        # Two different codes with the same description often means a duplicate material
        # master entry: stock and purchase orders may be split across both codes.
        unique_desc = descriptions.drop_duplicates("component_code").assign(
            _norm=lambda d: d["description"].map(_normalise_text)
        )
        for _, group in unique_desc.groupby("_norm"):
            codes = sorted(int(c) for c in group["component_code"])
            if len(codes) > 1:
                log.add(
                    Issue(
                        Severity.WARNING,
                        CROSS_SOURCE,
                        "same_description_different_codes",
                        f"Codes {codes} share the description {group['description'].iloc[0]!r}; "
                        "check whether they are the same material",
                        component_code=codes[0],
                    )
                )
        for code, group in descriptions.groupby("component_code"):
            distinct = sorted({_normalise_text(d) for d in group["description"]})
            if len(distinct) > 1:
                log.add(
                    Issue(
                        Severity.WARNING,
                        CROSS_SOURCE,
                        "conflicting_description",
                        f"Component {code} has {len(distinct)} different descriptions: {distinct}",
                        component_code=int(code),
                    )
                )
    return log


def check_sfg_descriptions(sfg_descriptions: pd.DataFrame, sfg_map: pd.DataFrame) -> IssueLog:
    """SFG descriptions in BOM sheets should match the mapping file.

    A mismatch often means rows in the side columns are shifted, i.e. the
    description belongs to a different product than the code on that row.
    """
    log = IssueLog()
    official = {
        int(r.sfg_code): _normalise_text(r.sfg_description)
        for r in sfg_map.itertuples()
        if isinstance(r.sfg_description, str)
    }
    for r in sfg_descriptions.itertuples():
        expected = official.get(int(r.sfg_code))
        if expected is not None and _normalise_text(r.description) != expected:
            log.add(
                Issue(
                    Severity.WARNING,
                    f"bom:{r.source_sheet}",
                    "sfg_description_mismatch",
                    f"BOM says {r.description!r}, mapping says {expected!r}",
                    excel_row=int(r.excel_row),
                    sfg_code=int(r.sfg_code),
                )
            )
    return log


def build_rm_master(bom: pd.DataFrame, descriptions: pd.DataFrame) -> pd.DataFrame:
    """One row per raw-material code, with its type, unit, description and usage count."""
    master = (
        bom.groupby(["component_code", "component_type", "unit"], as_index=False)
        .agg(used_in_sfg_count=("parent_code", "nunique"))
    )
    if descriptions.empty:
        master["description"] = None
    else:
        first_desc = descriptions.drop_duplicates("component_code")[["component_code", "description"]]
        master = master.merge(first_desc, on="component_code", how="left")
    return master[["component_code", "component_type", "unit", "description", "used_in_sfg_count"]].sort_values(
        ["component_type", "component_code"], ignore_index=True
    )


def build_sfg_bom_status(
    bom: pd.DataFrame, sfg_map: pd.DataFrame, required_types: tuple[str, ...]
) -> pd.DataFrame:
    """Per SFG: which component types are present, and whether the BOM is complete.

    Downstream code (BOM explosion) must only treat bom_complete == True as reliable;
    an incomplete BOM would silently understate raw-material requirements.
    """
    present = bom.groupby("parent_code")["component_type"].agg(set).to_dict()
    rows = []
    for r in sfg_map.itertuples():
        types = present.get(r.sfg_code, set())
        missing = [t for t in required_types if t not in types]
        rows.append(
            {
                "sfg_code": r.sfg_code,
                "fg_code": r.fg_code,
                "sfg_description": r.sfg_description,
                **{f"has_{t.lower()}": t in types for t in required_types},
                "bom_complete": not missing,
                "missing_types": ",".join(missing),
            }
        )
    return pd.DataFrame(rows)
