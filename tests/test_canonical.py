import pandas as pd
import pytest

from ml.data.preprocessing.calendar import PeakWeekRules
from ml.data.preprocessing.canonical import CANONICAL_SCHEMA, build_canonical
from ml.data.validation import validate_raw
from tests.conftest import GAP_SERIES, NEGATIVE_SERIES, WEEKS


@pytest.fixture
def canonical(raw_tables) -> pd.DataFrame:
    result = validate_raw(raw_tables)
    return build_canonical(result.tables, PeakWeekRules())


def _row(df: pd.DataFrame, store: int, dept: int, date: str) -> pd.Series:
    sel = df[(df.store_id == store) & (df.department_id == dept) & (df.date == date)]
    assert len(sel) == 1
    return sel.iloc[0]


def test_one_row_per_sales_row_and_schema(canonical, raw_tables):
    assert len(canonical) == len(raw_tables.train)
    assert list(canonical.columns) == list(CANONICAL_SCHEMA)
    assert {c: str(t) for c, t in canonical.dtypes.items()} == CANONICAL_SCHEMA


def test_sorted_by_series_then_date(canonical):
    expected = canonical.sort_values(["store_id", "department_id", "date"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(canonical, expected)


def test_original_holiday_flag_is_unchanged(canonical):
    assert _row(canonical, 1, 1, "2010-12-31").is_holiday
    assert not _row(canonical, 1, 1, "2010-12-24").is_holiday
    assert _row(canonical, 1, 1, "2010-11-26").is_holiday


def test_peak_shopping_week_flag(canonical):
    peak = set(canonical.loc[canonical.is_peak_shopping_week, "date"].dt.strftime("%Y-%m-%d"))
    assert peak == {"2010-11-26", "2010-12-24"}


def test_negative_sales_kept_and_flagged(canonical):
    neg = canonical[canonical.is_negative_sales]
    assert len(neg) == 1
    assert (neg.store_id.iloc[0], neg.department_id.iloc[0]) == NEGATIVE_SERIES
    assert neg.weekly_sales.iloc[0] == -25.5


def test_missing_markdowns_stay_missing_not_zero(canonical):
    early = canonical[canonical.date < WEEKS[10]]
    late = canonical[canonical.date >= WEEKS[10]]
    assert early.markdown_1.isna().all()
    assert (late.markdown_1 == 100.5).all()


def test_missing_weeks_are_not_filled(canonical):
    store, dept = GAP_SERIES
    series = canonical[(canonical.store_id == store) & (canonical.department_id == dept)]
    assert len(series) == len(WEEKS) - 1


def test_store_attributes_joined(canonical):
    row = _row(canonical, 2, 1, "2010-11-05")
    assert row.store_type == "B" and row.store_size == 100000
    assert row.temperature == 50.1 and row.cpi == 211.1


def test_inputs_are_not_modified(raw_tables):
    tables = validate_raw(raw_tables).tables
    before = tables.train.copy()
    build_canonical(tables, PeakWeekRules())
    pd.testing.assert_frame_equal(tables.train, before)
