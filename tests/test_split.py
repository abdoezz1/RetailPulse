import pandas as pd
import pytest

from ml.data.preprocessing.split import assign_split, compute_split

WALMART_WEEKS = pd.date_range("2010-02-05", "2012-10-26", freq="7D")


def test_walmart_calendar_gives_agreed_split():
    assert len(WALMART_WEEKS) == 143
    b = compute_split(WALMART_WEEKS, 0.70, 0.15, 0.15)
    assert (b.train_weeks, b.validation_weeks, b.test_weeks) == (100, 21, 22)
    assert b.to_dict() == {
        "method": "chronological_by_week",
        "train": {"start": "2010-02-05", "end": "2011-12-30", "weeks": 100},
        "validation": {"start": "2012-01-06", "end": "2012-05-25", "weeks": 21},
        "test": {"start": "2012-06-01", "end": "2012-10-26", "weeks": 22},
    }


def test_parts_are_consecutive_and_do_not_overlap():
    b = compute_split(WALMART_WEEKS, 0.70, 0.15, 0.15)
    week = pd.Timedelta(days=7)
    assert b.train_end < b.validation_start and b.validation_end < b.test_start
    assert b.validation_start - b.train_end == week
    assert b.test_start - b.validation_end == week


def test_every_row_of_a_week_gets_the_same_part_and_order_is_chronological():
    # Many rows per week, in shuffled order, like the real table.
    dates = pd.Series(list(WALMART_WEEKS) * 3).sample(frac=1, random_state=0).reset_index(drop=True)
    b = compute_split(dates, 0.70, 0.15, 0.15)
    labels = assign_split(dates, b)
    assert (labels.groupby(dates, observed=True).nunique() == 1).all()
    train, val, test = (dates[labels == p] for p in ("train", "validation", "test"))
    assert train.max() < val.min() and val.max() < test.min()
    assert len(train) + len(val) + len(test) == len(dates)


@pytest.mark.parametrize("fractions", [(0.7, 0.2, 0.2), (0.7, 0.3, 0.0), (1.2, -0.1, -0.1)])
def test_invalid_fractions_are_rejected(fractions):
    with pytest.raises(ValueError):
        compute_split(WALMART_WEEKS, *fractions)


def test_too_few_weeks_is_rejected():
    with pytest.raises(ValueError, match="too few"):
        compute_split(WALMART_WEEKS[:3], 0.70, 0.15, 0.15)


def test_dates_outside_the_split_are_rejected():
    b = compute_split(WALMART_WEEKS, 0.70, 0.15, 0.15)
    with pytest.raises(ValueError, match="outside"):
        assign_split(pd.Series(pd.to_datetime(["2013-01-04"])), b)
