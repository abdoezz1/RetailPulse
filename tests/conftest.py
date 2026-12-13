"""Shared fixtures: a small synthetic copy of the Walmart files, written in Kaggle's exact format
(booleans as TRUE/FALSE, missing values as NA). Tests never need the real dataset."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from ml.data.ingestion.loader import RawTables
from ml.data.pipeline import DataConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "data.yaml"

# 20 Fridays: covers Thanksgiving week (2010-11-26), pre-Christmas (2010-12-24),
# the flagged Christmas week (2010-12-31) and the Super Bowl week (2011-02-11).
WEEKS = pd.date_range("2010-11-05", periods=20, freq="7D")
HOLIDAY_WEEKS = {"2010-11-26", "2010-12-31", "2011-02-11"}
GAP_SERIES, GAP_WEEK_INDEX = (2, 2), 5  # store 2 / dept 2 has no row for this week
NEGATIVE_SERIES, NEGATIVE_WEEK_INDEX = (2, 1), 3
MARKDOWN_START_INDEX = 10  # markdowns are "NA" before this week, like the real data


def _flag(date: str) -> str:
    return "TRUE" if date in HOLIDAY_WEEKS else "FALSE"


def make_raw_frames() -> dict[str, pd.DataFrame]:
    train_rows = []
    for store in (1, 2):
        for dept in (1, 2):
            for i, week in enumerate(WEEKS):
                if (store, dept) == GAP_SERIES and i == GAP_WEEK_INDEX:
                    continue
                sales = 1000.0 * store + 100.0 * dept + i
                if (store, dept) == NEGATIVE_SERIES and i == NEGATIVE_WEEK_INDEX:
                    sales = -25.5
                day = week.strftime("%Y-%m-%d")
                train_rows.append(
                    {
                        "Store": str(store),
                        "Dept": str(dept),
                        "Date": day,
                        "Weekly_Sales": str(sales),
                        "IsHoliday": _flag(day),
                    }
                )
    feature_rows = []
    for store in (1, 2):
        for i, week in enumerate(WEEKS):
            day = week.strftime("%Y-%m-%d")
            md = "NA" if i < MARKDOWN_START_INDEX else "100.5"
            feature_rows.append(
                {
                    "Store": str(store),
                    "Date": day,
                    "Temperature": "50.1",
                    "Fuel_Price": "2.9",
                    **{f"MarkDown{k}": md for k in range(1, 6)},
                    "CPI": "211.1",
                    "Unemployment": "8.1",
                    "IsHoliday": _flag(day),
                }
            )
    stores = [
        {"Store": "1", "Type": "A", "Size": "151315"},
        {"Store": "2", "Type": "B", "Size": "100000"},
    ]
    return {
        "train": pd.DataFrame(train_rows, dtype=str),
        "features": pd.DataFrame(feature_rows, dtype=str),
        "stores": pd.DataFrame(stores, dtype=str),
    }


def write_raw(raw_dir: Path, frames: dict[str, pd.DataFrame]) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        df.to_csv(raw_dir / f"{name}.csv", index=False)


@pytest.fixture
def raw_frames() -> dict[str, pd.DataFrame]:
    return make_raw_frames()


@pytest.fixture
def raw_tables(raw_frames: dict[str, pd.DataFrame]) -> RawTables:
    return RawTables(**{k: v.copy() for k, v in raw_frames.items()})


@pytest.fixture
def make_config(tmp_path: Path) -> Callable[[dict[str, pd.DataFrame]], DataConfig]:
    """Write the given frames as raw CSVs under tmp_path and return a config pointing at them."""

    def _make(frames: dict[str, pd.DataFrame]) -> DataConfig:
        cfg = DataConfig.from_yaml(CONFIG_PATH, root=tmp_path)
        write_raw(cfg.raw_dir, frames)
        return cfg

    return _make
