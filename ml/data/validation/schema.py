"""Expected columns of the raw Walmart files and how to read each one."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ColumnKind = Literal["int", "float", "bool", "date", "text"]

# Text that means "no value" in the raw files. Kaggle writes "NA".
MISSING_TOKENS = frozenset({"", "NA", "NaN", "nan", "N/A", "null", "NULL"})
TRUE_TOKENS = frozenset({"TRUE", "True", "true"})
FALSE_TOKENS = frozenset({"FALSE", "False", "false"})
DATE_FORMAT = "%Y-%m-%d"


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    kind: ColumnKind
    required: bool  # True: a missing value is an error. False: missing is allowed and reported.


MARKDOWN_COLUMNS = tuple(f"MarkDown{i}" for i in range(1, 6))

TRAIN_SCHEMA = (
    ColumnSpec("Store", "int", True),
    ColumnSpec("Dept", "int", True),
    ColumnSpec("Date", "date", True),
    ColumnSpec("Weekly_Sales", "float", True),
    ColumnSpec("IsHoliday", "bool", True),
)

FEATURES_SCHEMA = (
    ColumnSpec("Store", "int", True),
    ColumnSpec("Date", "date", True),
    ColumnSpec("Temperature", "float", False),
    ColumnSpec("Fuel_Price", "float", False),
    *(ColumnSpec(c, "float", False) for c in MARKDOWN_COLUMNS),
    ColumnSpec("CPI", "float", False),
    ColumnSpec("Unemployment", "float", False),
    ColumnSpec("IsHoliday", "bool", True),
)

STORES_SCHEMA = (
    ColumnSpec("Store", "int", True),
    ColumnSpec("Type", "text", True),
    ColumnSpec("Size", "int", True),
)

SCHEMAS: dict[str, tuple[ColumnSpec, ...]] = {
    "train": TRAIN_SCHEMA,
    "features": FEATURES_SCHEMA,
    "stores": STORES_SCHEMA,
}

KNOWN_STORE_TYPES = frozenset({"A", "B", "C"})

# Plausible ranges for external features; values outside are reported as warnings, not removed.
PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
    "Temperature": (-60.0, 140.0),  # degrees Fahrenheit
    "Fuel_Price": (0.01, 20.0),  # dollars per gallon
    "CPI": (0.01, 1000.0),
    "Unemployment": (0.0, 100.0),  # percent
}

SHORT_SERIES_WEEKS = 10
