"""Validation report: a list of issues, each with a severity, a count and example rows."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import pandas as pd

Severity = Literal["error", "warning", "info"]

MAX_EXAMPLES = 5


@dataclass(frozen=True)
class Issue:
    """One finding. ``error`` stops the pipeline; ``warning`` and ``info`` are recorded only."""

    code: str
    severity: Severity
    table: str
    message: str
    count: int
    examples: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)

    def add(self, issue: Issue) -> None:
        self.issues.append(issue)

    def by_severity(self, severity: Severity) -> list[Issue]:
        return [i for i in self.issues if i.severity == severity]

    @property
    def has_errors(self) -> bool:
        return any(i.severity == "error" for i in self.issues)

    @property
    def status(self) -> str:
        if self.has_errors:
            return "failed"
        if self.by_severity("warning"):
            return "passed_with_warnings"
        return "passed"

    def codes(self) -> set[str]:
        return {i.code for i in self.issues}

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "summary": {s: len(self.by_severity(s)) for s in ("error", "warning", "info")},
            "issues": [asdict(i) for i in self.issues],
        }


def examples(
    rows: pd.DataFrame, columns: list[str] | None = None, *, raw_rows: bool = True
) -> list[dict[str, Any]]:
    """Up to MAX_EXAMPLES rows as JSON-safe dicts.

    When ``raw_rows`` is True the frame still has the raw file's row index, and ``csv_line`` gives
    the line number in the CSV (header is line 1) so a person can find the row. Pass False for
    derived frames (aggregations, merges) whose index means nothing in the file.
    """
    picked = rows.head(MAX_EXAMPLES)
    if columns is not None:
        picked = picked[columns]
    out = []
    for idx, row in picked.iterrows():
        record: dict[str, Any] = {"csv_line": int(idx) + 2} if raw_rows else {}
        for col, val in row.items():
            if pd.isna(val):
                record[str(col)] = None
            elif isinstance(val, pd.Timestamp):
                record[str(col)] = val.strftime("%Y-%m-%d")
            elif hasattr(val, "item"):
                record[str(col)] = val.item()
            else:
                record[str(col)] = val
        out.append(record)
    return out
