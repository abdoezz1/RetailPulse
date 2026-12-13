"""Chronological train / validation / test split by week.

Weeks are sorted by date and cut into three consecutive blocks. No week belongs to two parts and
every row of a week lands in the same part, so the model never sees a later week while training.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import pandas as pd

SPLIT_NAMES = ("train", "validation", "test")


@dataclass(frozen=True)
class SplitBoundaries:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_weeks: int
    validation_weeks: int
    test_weeks: int

    def to_dict(self) -> dict[str, Any]:
        def day(ts: pd.Timestamp) -> str:
            return ts.strftime("%Y-%m-%d")

        return {
            "method": "chronological_by_week",
            "train": {
                "start": day(self.train_start),
                "end": day(self.train_end),
                "weeks": self.train_weeks,
            },
            "validation": {
                "start": day(self.validation_start),
                "end": day(self.validation_end),
                "weeks": self.validation_weeks,
            },
            "test": {
                "start": day(self.test_start),
                "end": day(self.test_end),
                "weeks": self.test_weeks,
            },
        }


def compute_split(
    dates: Iterable, train_fraction: float, validation_fraction: float, test_fraction: float
) -> SplitBoundaries:
    """Cut the distinct weeks in ``dates`` into consecutive train/validation/test blocks.

    Week counts are floor(n * fraction) for train and train+validation; test gets the rest.
    """
    fractions = (train_fraction, validation_fraction, test_fraction)
    if any(f <= 0 for f in fractions):
        raise ValueError(f"Every split fraction must be positive, got {fractions}")
    if not math.isclose(sum(fractions), 1.0, abs_tol=1e-9):
        raise ValueError(f"Split fractions must sum to 1, got {sum(fractions)}")

    weeks = pd.Series(pd.to_datetime(pd.Series(list(dates))).dropna().unique()).sort_values()
    weeks = weeks.reset_index(drop=True)
    n = len(weeks)
    # The tiny epsilon stops float error (e.g. 0.7 * 100 = 69.999...) from losing a week.
    n_train = math.floor(n * train_fraction + 1e-9)
    n_train_val = math.floor(n * (train_fraction + validation_fraction) + 1e-9)
    if n_train < 1 or n_train_val - n_train < 1 or n - n_train_val < 1:
        raise ValueError(f"{n} weeks are too few for fractions {fractions}: a part would be empty")

    return SplitBoundaries(
        train_start=weeks[0],
        train_end=weeks[n_train - 1],
        validation_start=weeks[n_train],
        validation_end=weeks[n_train_val - 1],
        test_start=weeks[n_train_val],
        test_end=weeks[n - 1],
        train_weeks=n_train,
        validation_weeks=n_train_val - n_train,
        test_weeks=n - n_train_val,
    )


def assign_split(dates: pd.Series, b: SplitBoundaries) -> pd.Series:
    """Label each date train / validation / test. Dates outside the split range raise an error."""
    d = pd.to_datetime(dates)
    outside = (d < b.train_start) | (d > b.test_end)
    if outside.any():
        raise ValueError(f"{int(outside.sum())} dates fall outside the split range")
    labels = pd.Series("test", index=d.index, dtype="object")
    labels[d <= b.validation_end] = "validation"
    labels[d <= b.train_end] = "train"
    return labels.astype(pd.CategoricalDtype(SPLIT_NAMES, ordered=True))
