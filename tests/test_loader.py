from pathlib import Path

import pytest

from ml.data.ingestion.loader import load_raw_tables
from tests.conftest import write_raw

FILES = {"train": "train.csv", "features": "features.csv", "stores": "stores.csv"}


def test_reads_every_cell_as_text(tmp_path: Path, raw_frames):
    write_raw(tmp_path, raw_frames)
    tables = load_raw_tables(tmp_path, FILES)
    assert len(tables.train) == len(raw_frames["train"])
    # "NA" must stay the literal text "NA" so the validator decides what it means.
    assert (tables.features["MarkDown1"] == "NA").any()
    assert tables.train["IsHoliday"].isin(["TRUE", "FALSE"]).all()


def test_missing_file_gives_clear_error(tmp_path: Path, raw_frames):
    write_raw(tmp_path, {"train": raw_frames["train"], "stores": raw_frames["stores"]})
    with pytest.raises(FileNotFoundError, match="features.csv"):
        load_raw_tables(tmp_path, FILES)


def test_config_must_name_all_files(tmp_path: Path):
    with pytest.raises(ValueError, match="stores"):
        load_raw_tables(tmp_path, {"train": "train.csv", "features": "features.csv"})
