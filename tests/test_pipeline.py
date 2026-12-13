import hashlib
import json

import pandas as pd
import pytest

from ml.data.pipeline import DataValidationError, main, run_data_pipeline


def _hashes(directory):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob("*.csv")}


def test_pipeline_writes_all_outputs_and_leaves_raw_untouched(make_config, raw_frames):
    cfg = make_config(raw_frames)
    before = _hashes(cfg.raw_dir)

    result = run_data_pipeline(cfg)

    assert _hashes(cfg.raw_dir) == before
    for path in result.output_paths.values():
        assert path.is_file()

    saved = pd.read_parquet(result.output_paths["canonical"])
    pd.testing.assert_frame_equal(saved, result.canonical, check_dtype=False)
    assert len(saved) == len(raw_frames["train"])

    meta = json.loads(result.output_paths["metadata"].read_text())
    assert meta["canonical"]["rows"] == len(saved)
    assert meta["canonical"]["peak_shopping_weeks"] == ["2010-11-26", "2010-12-24"]
    assert set(meta["inputs"]) == {"train", "features", "stores"}
    assert all(len(v["sha256"]) == 64 for v in meta["inputs"].values())
    assert meta["validation_status"] == "passed_with_warnings"

    splits = json.loads(result.output_paths["splits"].read_text())
    assert splits["train"]["weeks"] + splits["validation"]["weeks"] + splits["test"]["weeks"] == 20


def test_validation_error_stops_before_writing_data(make_config, raw_frames):
    train = raw_frames["train"]
    raw_frames["train"] = pd.concat([train, train.iloc[[0]]], ignore_index=True)
    cfg = make_config(raw_frames)

    with pytest.raises(DataValidationError, match=r"repeat an existing Store \+ Dept \+ Date"):
        run_data_pipeline(cfg)

    report = json.loads((cfg.processed_dir / cfg.outputs["validation_report"]).read_text())
    assert report["status"] == "failed"
    assert not (cfg.processed_dir / cfg.outputs["canonical"]).exists()


def test_cli_returns_1_when_raw_data_is_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    from tests.conftest import CONFIG_PATH

    assert main(["--config", str(CONFIG_PATH)]) == 1
