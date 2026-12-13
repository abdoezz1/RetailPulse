"""Check the raw tables and convert them to typed tables.

Nothing is deleted or changed here. Every problem becomes an ``Issue`` in the report:
- ``error``: the data can't be used safely (missing columns, unreadable values, duplicates,
  sales rows without store or feature records). The pipeline stops.
- ``warning``: suspicious but usable (negative sales, mismatched holiday flags, odd ranges).
- ``info``: facts worth knowing (missing markdowns, series with gaps, short series).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ml.data.ingestion.loader import RawTables
from ml.data.validation.report import Issue, ValidationReport, examples
from ml.data.validation.schema import (
    DATE_FORMAT,
    FALSE_TOKENS,
    KNOWN_STORE_TYPES,
    MARKDOWN_COLUMNS,
    MISSING_TOKENS,
    PLAUSIBLE_RANGES,
    SCHEMAS,
    SHORT_SERIES_WEEKS,
    TRUE_TOKENS,
    ColumnSpec,
)


@dataclass(frozen=True)
class TypedTables:
    """The raw tables with proper types. Column names are unchanged from the raw files."""

    train: pd.DataFrame
    features: pd.DataFrame
    stores: pd.DataFrame


@dataclass(frozen=True)
class ValidationResult:
    report: ValidationReport
    tables: TypedTables | None  # None when columns are missing and typing was impossible


def _parse_column(raw: pd.Series, spec: ColumnSpec) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (values, invalid_mask, missing_mask). ``invalid`` = present but unreadable."""
    text = raw.astype(str).str.strip()
    missing = text.isin(MISSING_TOKENS)
    present = text.where(~missing)

    if spec.kind == "text":
        values = present.astype("string")
        invalid = pd.Series(False, index=raw.index)
    elif spec.kind == "date":
        values = pd.to_datetime(present, format=DATE_FORMAT, errors="coerce")
        invalid = values.isna() & ~missing
    elif spec.kind in ("int", "float"):
        numbers = pd.to_numeric(present, errors="coerce").astype("float64")
        invalid = (numbers.isna() | ~np.isfinite(numbers)) & ~missing
        if spec.kind == "int":
            invalid |= numbers.notna() & (numbers % 1 != 0)
            values = numbers.where(~invalid).astype("Int64")
        else:
            values = numbers.where(~invalid)
    elif spec.kind == "bool":
        is_true, is_false = text.isin(TRUE_TOKENS), text.isin(FALSE_TOKENS)
        values = pd.Series(pd.NA, index=raw.index, dtype="boolean")
        values[is_true] = True
        values[is_false] = False
        invalid = ~(is_true | is_false) & ~missing
    else:  # pragma: no cover - guarded by the ColumnKind literal
        raise ValueError(f"Unknown column kind: {spec.kind}")
    return values, invalid, missing


def _type_table(name: str, raw: pd.DataFrame, report: ValidationReport) -> pd.DataFrame | None:
    specs = SCHEMAS[name]
    missing_cols = [s.name for s in specs if s.name not in raw.columns]
    if missing_cols:
        report.add(
            Issue(
                "missing_columns",
                "error",
                name,
                f"Required columns are missing: {', '.join(missing_cols)}",
                len(missing_cols),
            )
        )
        return None
    extra = [c for c in raw.columns if c not in {s.name for s in specs}]
    if extra:
        report.add(
            Issue("extra_columns", "info", name, f"Columns ignored: {', '.join(extra)}", len(extra))
        )

    typed: dict[str, pd.Series] = {}
    for spec in specs:
        values, invalid, missing = _parse_column(raw[spec.name], spec)
        if invalid.any():
            report.add(
                Issue(
                    "invalid_values",
                    "error",
                    name,
                    f"{spec.name}: {int(invalid.sum())} values cannot be read as {spec.kind}",
                    int(invalid.sum()),
                    examples(raw[invalid], [spec.name]),
                )
            )
        if spec.required and missing.any():
            report.add(
                Issue(
                    "missing_required_values",
                    "error",
                    name,
                    f"{spec.name}: {int(missing.sum())} rows have no value",
                    int(missing.sum()),
                    examples(raw[missing]),
                )
            )
        typed[spec.name] = values
    return pd.DataFrame(typed, index=raw.index)


def _check_duplicates(
    name: str, df: pd.DataFrame, keys: list[str], report: ValidationReport
) -> None:
    dup = df.duplicated(keys, keep=False) & df[keys].notna().all(axis=1)
    if dup.any():
        n = int(df[dup].duplicated(keys).sum())
        report.add(
            Issue(
                "duplicate_rows",
                "error",
                name,
                f"{n} rows repeat an existing {' + '.join(keys)} combination",
                n,
                examples(df[dup].sort_values(keys), keys),
            )
        )


def _check_calendar(train: pd.DataFrame, report: ValidationReport) -> None:
    dates = pd.Series(sorted(train["Date"].dropna().unique()))
    if dates.empty:
        return
    weekdays = dates.dt.day_of_week.unique()
    gaps = dates.diff().dropna().dt.days
    if len(weekdays) > 1 or (gaps % 7 != 0).any():
        report.add(
            Issue(
                "irregular_dates",
                "error",
                "train",
                "Dates are not weekly on a single weekday, so weeks can't be aligned",
                int(len(weekdays)),
            )
        )
        return
    missing_weeks = int((gaps // 7 - 1).sum())
    if missing_weeks:
        report.add(
            Issue(
                "missing_calendar_weeks",
                "warning",
                "train",
                f"{missing_weeks} weeks have no sales rows at all in any store",
                missing_weeks,
            )
        )


def _check_sales_values(train: pd.DataFrame, report: ValidationReport) -> None:
    neg = train["Weekly_Sales"] < 0
    if neg.any():
        report.add(
            Issue(
                "negative_sales",
                "warning",
                "train",
                f"{int(neg.sum())} rows have negative weekly sales (net returns). Kept as-is and "
                "flagged with is_negative_sales.",
                int(neg.sum()),
                examples(train[neg].sort_values("Weekly_Sales")),
            )
        )
    zero = train["Weekly_Sales"] == 0
    if zero.any():
        report.add(
            Issue(
                "zero_sales",
                "info",
                "train",
                f"{int(zero.sum())} rows have exactly zero weekly sales",
                int(zero.sum()),
                examples(train[zero]),
            )
        )


def _check_series(train: pd.DataFrame, report: ValidationReport) -> None:
    g = train.dropna(subset=["Store", "Dept", "Date"]).groupby(["Store", "Dept"])["Date"]
    stats = g.agg(["min", "max", "count"])
    if stats.empty:
        return
    expected = (stats["max"] - stats["min"]).dt.days // 7 + 1
    gappy = stats[expected > stats["count"]]
    if len(gappy):
        missing = int((expected - stats["count"]).sum())
        report.add(
            Issue(
                "series_gaps",
                "info",
                "train",
                f"{len(gappy)} store-department series have missing weeks inside their date range "
                f"({missing} missing weeks in total). They are not filled.",
                len(gappy),
                examples(
                    gappy.reset_index().rename(columns={"count": "weeks_present"}), raw_rows=False
                ),
            )
        )
    short = stats[stats["count"] < SHORT_SERIES_WEEKS]
    if len(short):
        report.add(
            Issue(
                "short_series",
                "info",
                "train",
                f"{len(short)} series have fewer than {SHORT_SERIES_WEEKS} weeks of sales",
                len(short),
                examples(
                    short.reset_index().rename(columns={"count": "weeks_present"}), raw_rows=False
                ),
            )
        )


def _check_relationships(t: TypedTables, report: ValidationReport) -> None:
    train, features, stores = t.train, t.features, t.stores

    unknown_store = ~train["Store"].isin(stores["Store"].dropna())
    if unknown_store.any():
        report.add(
            Issue(
                "unknown_store",
                "error",
                "train",
                f"{int(unknown_store.sum())} sales rows use a store id that is not in stores.csv",
                int(unknown_store.sum()),
                examples(train[unknown_store], ["Store", "Dept", "Date"]),
            )
        )

    keys = ["Store", "Date"]
    joined = train.merge(features, on=keys, how="left", suffixes=("", "_features"), indicator=True)
    joined.index = train.index
    no_features = joined["_merge"] == "left_only"
    if no_features.any():
        report.add(
            Issue(
                "missing_features",
                "error",
                "train",
                f"{int(no_features.sum())} sales rows have no matching row in features.csv",
                int(no_features.sum()),
                examples(train[no_features], ["Store", "Dept", "Date"]),
            )
        )

    matched = joined[~no_features]
    mismatch = matched["IsHoliday"] != matched["IsHoliday_features"]
    if mismatch.any():
        report.add(
            Issue(
                "holiday_flag_mismatch",
                "warning",
                "train",
                f"{int(mismatch.sum())} rows have a different IsHoliday in train and features; "
                "the train value is used",
                int(mismatch.sum()),
                examples(
                    matched[mismatch], ["Store", "Dept", "Date", "IsHoliday", "IsHoliday_features"]
                ),
            )
        )

    # Missing feature values only matter for weeks that have sales.
    used = features.merge(train[keys].drop_duplicates(), on=keys, how="inner")
    for col in MARKDOWN_COLUMNS:
        n = int(used[col].isna().sum())
        if n:
            first = used.loc[used[col].notna(), "Date"].min()
            since = f"; first value on {first:%Y-%m-%d}" if pd.notna(first) else ""
            report.add(
                Issue(
                    "markdown_missing",
                    "info",
                    "features",
                    f"{col}: {n} store-weeks with sales have no value{since}. Left missing, not 0.",
                    n,
                )
            )
    for col in ("Temperature", "Fuel_Price", "CPI", "Unemployment"):
        n = int(used[col].isna().sum())
        if n:
            report.add(
                Issue(
                    "missing_feature_values",
                    "warning",
                    "features",
                    f"{col}: {n} store-weeks with sales have no value",
                    n,
                    examples(used[used[col].isna()], ["Store", "Date", col], raw_rows=False),
                )
            )
    for col, (lo, hi) in PLAUSIBLE_RANGES.items():
        out = used[col].notna() & ~used[col].between(lo, hi)
        if out.any():
            report.add(
                Issue(
                    "out_of_range",
                    "warning",
                    "features",
                    f"{col}: {int(out.sum())} values outside the plausible range {lo} to {hi}",
                    int(out.sum()),
                    examples(used[out], ["Store", "Date", col], raw_rows=False),
                )
            )
    neg_md = (used[list(MARKDOWN_COLUMNS)] < 0).sum()
    if neg_md.any():
        detail = ", ".join(f"{c}: {int(n)}" for c, n in neg_md.items() if n)
        report.add(
            Issue(
                "negative_markdowns",
                "warning",
                "features",
                f"Negative markdown values ({detail}). Kept as-is.",
                int(neg_md.sum()),
            )
        )

    bad_size = stores["Size"].notna() & (stores["Size"] <= 0)
    if bad_size.any():
        report.add(
            Issue(
                "invalid_store_size",
                "error",
                "stores",
                f"{int(bad_size.sum())} stores have a size of zero or less",
                int(bad_size.sum()),
                examples(stores[bad_size]),
            )
        )
    odd_type = stores["Type"].notna() & ~stores["Type"].isin(KNOWN_STORE_TYPES)
    if odd_type.any():
        report.add(
            Issue(
                "unexpected_store_type",
                "warning",
                "stores",
                f"{int(odd_type.sum())} stores have a type other than A, B or C",
                int(odd_type.sum()),
                examples(stores[odd_type]),
            )
        )


def validate_raw(raw: RawTables) -> ValidationResult:
    """Run every check on the raw tables. Never modifies or drops data."""
    report = ValidationReport()
    typed = {name: _type_table(name, getattr(raw, name), report) for name in SCHEMAS}
    if any(df is None for df in typed.values()):
        return ValidationResult(report, None)

    tables = TypedTables(typed["train"], typed["features"], typed["stores"])
    _check_duplicates("train", tables.train, ["Store", "Dept", "Date"], report)
    _check_duplicates("features", tables.features, ["Store", "Date"], report)
    _check_duplicates("stores", tables.stores, ["Store"], report)
    _check_calendar(tables.train, report)
    _check_sales_values(tables.train, report)
    _check_series(tables.train, report)
    _check_relationships(tables, report)
    return ValidationResult(report, tables)
