"""A tiny, explicit data-quality issue log.

Validation never fixes or drops data silently: every problem becomes an Issue,
and the full list is written to validation_report.csv.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum

import pandas as pd


class Severity(str, Enum):
    ERROR = "ERROR"  # row cannot be used (excluded from clean output)
    WARNING = "WARNING"  # row is used, but something is missing or suspicious


@dataclass(frozen=True)
class Issue:
    severity: Severity
    source: str  # file/sheet the problem came from
    check: str  # short machine-friendly name of the check
    message: str  # human-readable explanation
    excel_row: int | None = None  # 1-based row number as seen in Excel
    sfg_code: int | None = None
    component_code: int | None = None


@dataclass
class IssueLog:
    issues: list[Issue] = field(default_factory=list)

    def add(self, issue: Issue) -> None:
        self.issues.append(issue)

    def extend(self, other: IssueLog) -> None:
        self.issues.extend(other.issues)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity is Severity.ERROR]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity is Severity.WARNING]

    def to_frame(self) -> pd.DataFrame:
        columns = list(Issue.__dataclass_fields__)
        rows = [{**asdict(i), "severity": i.severity.value} for i in self.issues]
        return pd.DataFrame(rows, columns=columns)
