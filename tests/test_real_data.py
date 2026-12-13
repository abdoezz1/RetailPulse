"""Checks against the real Kaggle files. Skipped automatically when data/raw is empty
(e.g. in CI), because the dataset is never committed."""

import dataclasses

import pytest

from ml.data.pipeline import DataConfig, run_data_pipeline
from tests.conftest import CONFIG_PATH, REPO_ROOT

pytestmark = pytest.mark.real_data

RAW = REPO_ROOT / "data" / "raw"
if not all((RAW / f).is_file() for f in ("train.csv", "features.csv", "stores.csv")):
    pytest.skip("Kaggle data not present in data/raw", allow_module_level=True)


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    cfg = DataConfig.from_yaml(CONFIG_PATH, root=REPO_ROOT)
    cfg = dataclasses.replace(cfg, processed_dir=tmp_path_factory.mktemp("processed"))
    return run_data_pipeline(cfg)


def test_shape_matches_known_facts(result):
    df = result.canonical
    assert len(df) == 421_570
    assert df.date.nunique() == 143
    assert df.groupby(["store_id", "department_id"]).ngroups == 3_331
    assert df.store_id.nunique() == 45 and df.department_id.nunique() == 81


def test_no_errors_and_expected_findings(result):
    report = result.report
    assert not report.has_errors
    assert {"negative_sales", "series_gaps", "short_series", "markdown_missing"} <= report.codes()
    neg = next(i for i in report.issues if i.code == "negative_sales")
    assert neg.count == 1_285


def test_agreed_split(result):
    assert result.split.to_dict()["validation"] == {
        "start": "2012-01-06",
        "end": "2012-05-25",
        "weeks": 21,
    }
    assert (result.split.train_weeks, result.split.test_weeks) == (100, 22)


def test_holiday_flags(result):
    df = result.canonical
    peak = sorted(df.loc[df.is_peak_shopping_week, "date"].dt.strftime("%Y-%m-%d").unique())
    assert peak == ["2010-11-26", "2010-12-24", "2011-11-25", "2011-12-23"]
    # Walmart's original flag still marks the week containing Christmas Day.
    holidays = set(df.loc[df.is_holiday, "date"].dt.strftime("%Y-%m-%d"))
    assert {"2010-12-31", "2011-12-30"} <= holidays
    assert "2010-12-24" not in holidays


def test_markdowns_start_in_november_2011(result):
    df = result.canonical
    assert df.loc[df.markdown_1.notna(), "date"].min().strftime("%Y-%m-%d") == "2011-11-11"
    assert df.loc[df.date < "2011-11-11", ["markdown_1", "markdown_5"]].isna().all().all()
