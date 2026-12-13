"""Load the raw Walmart CSV files.

Every column is read as text on purpose: converting types is the validator's job, so that a bad
value (e.g. "abc" in Weekly_Sales) is reported instead of silently becoming NaN or crashing here.
The raw files are only ever read, never written.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class RawTables:
    """The three usable raw files, every cell as text exactly as it appears in the CSV."""

    train: pd.DataFrame
    features: pd.DataFrame
    stores: pd.DataFrame


def _read_text_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Raw data file not found: {path}. Download the Kaggle data into this folder "
            "(see data/README.md)."
        )
    # keep_default_na=False keeps "NA" as literal text; the validator decides what it means.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_raw_tables(raw_dir: Path, files: dict[str, str]) -> RawTables:
    """Read train, features and stores from ``raw_dir`` using the file names in ``files``."""
    missing_keys = {"train", "features", "stores"} - files.keys()
    if missing_keys:
        raise ValueError(f"raw_files config is missing entries for: {sorted(missing_keys)}")
    return RawTables(
        train=_read_text_csv(raw_dir / files["train"]),
        features=_read_text_csv(raw_dir / files["features"]),
        stores=_read_text_csv(raw_dir / files["stores"]),
    )
