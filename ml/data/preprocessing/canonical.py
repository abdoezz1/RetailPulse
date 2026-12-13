"""Build the canonical sales table: one row per store, department and week.

train (Store, Dept, Date) --join Store+Date--> features --join Store--> stores

Rows are never added or removed: the output has exactly one row per sales row in train.
Missing values stay missing (no imputation here; anything fitted to data belongs to the feature
pipeline and must be fitted on the training period only).
"""

from __future__ import annotations

import pandas as pd

from ml.data.preprocessing.calendar import PeakWeekRules, peak_shopping_week_flags
from ml.data.validation.validator import TypedTables

MARKDOWN_RENAME = {f"MarkDown{i}": f"markdown_{i}" for i in range(1, 6)}

RENAME = {
    "Store": "store_id",
    "Dept": "department_id",
    "Date": "date",
    "Weekly_Sales": "weekly_sales",
    "IsHoliday": "is_holiday",
    "Temperature": "temperature",
    "Fuel_Price": "fuel_price",
    "CPI": "cpi",
    "Unemployment": "unemployment",
    "Type": "store_type",
    "Size": "store_size",
    **MARKDOWN_RENAME,
}

# Column order and dtypes of the canonical table. See docs/data_dictionary.md.
CANONICAL_SCHEMA: dict[str, str] = {
    "date": "datetime64[ns]",
    "store_id": "int32",
    "department_id": "int32",
    "weekly_sales": "float64",
    "is_holiday": "bool",
    "is_peak_shopping_week": "bool",
    "is_negative_sales": "bool",
    "temperature": "float64",
    "fuel_price": "float64",
    "cpi": "float64",
    "unemployment": "float64",
    **{c: "float64" for c in MARKDOWN_RENAME.values()},
    "store_type": "string",
    "store_size": "int64",
}

SERIES_KEYS = ["store_id", "department_id"]


class CanonicalBuildError(RuntimeError):
    """The join produced an unexpected result (validation should have caught the cause)."""


def build_canonical(tables: TypedTables, peak_rules: PeakWeekRules) -> pd.DataFrame:
    """Join train, features and stores into the canonical table. Inputs are not modified."""
    train = tables.train.rename(columns=RENAME)
    features = tables.features.drop(columns=["IsHoliday"]).rename(columns=RENAME)
    stores = tables.stores.rename(columns=RENAME)

    df = train.merge(features, on=["store_id", "date"], how="left", validate="many_to_one")
    df = df.merge(stores, on="store_id", how="left", validate="many_to_one")
    if len(df) != len(train):
        raise CanonicalBuildError(f"Join changed the row count: {len(train)} -> {len(df)}")

    required = ["store_id", "department_id", "date", "weekly_sales", "is_holiday", "store_size"]
    if df[required].isna().any().any():
        raise CanonicalBuildError(
            "Required canonical columns contain missing values: "
            f"{df[required].isna().sum()[lambda s: s > 0].to_dict()}"
        )

    df["is_negative_sales"] = df["weekly_sales"] < 0
    df["is_peak_shopping_week"] = peak_shopping_week_flags(df["date"], peak_rules)

    df = df[list(CANONICAL_SCHEMA)].astype(CANONICAL_SCHEMA)
    return df.sort_values(["store_id", "department_id", "date"]).reset_index(drop=True)
