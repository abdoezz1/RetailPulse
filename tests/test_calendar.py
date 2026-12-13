import datetime as dt

import pandas as pd
import pytest

from ml.data.preprocessing.calendar import (
    PeakWeekRules,
    peak_shopping_week_flags,
    thanksgiving_date,
)


@pytest.mark.parametrize(
    "year, expected",
    [
        (2010, dt.date(2010, 11, 25)),
        (2011, dt.date(2011, 11, 24)),
        (2012, dt.date(2012, 11, 22)),
        (2013, dt.date(2013, 11, 28)),
    ],
)
def test_thanksgiving_is_fourth_thursday(year, expected):
    assert thanksgiving_date(year) == expected


@pytest.mark.parametrize(
    "week_end, expected",
    [
        ("2010-11-19", False),
        ("2010-11-26", True),  # contains Thanksgiving 2010-11-25
        ("2010-12-17", False),
        ("2010-12-24", True),  # pre-Christmas peak
        ("2010-12-31", False),  # contains Christmas Day, but sales drop: not a peak week
        ("2011-11-25", True),
        ("2011-12-23", True),
        ("2011-12-30", False),
        ("2012-02-10", False),  # Super Bowl: a holiday, not a peak shopping week
    ],
)
def test_peak_shopping_weeks_on_real_walmart_dates(week_end, expected):
    flags = peak_shopping_week_flags(pd.Series(pd.to_datetime([week_end])), PeakWeekRules())
    assert bool(flags.iloc[0]) is expected


def test_rule_is_not_tied_to_fridays():
    # A Saturday-ending week that contains Thanksgiving 2012 (Thu 22 Nov) is still flagged.
    flags = peak_shopping_week_flags(pd.Series(pd.to_datetime(["2012-11-24"])), PeakWeekRules())
    assert flags.iloc[0]


def test_thanksgiving_rule_can_be_disabled():
    rules = PeakWeekRules(thanksgiving_week=False)
    flags = peak_shopping_week_flags(pd.Series(pd.to_datetime(["2010-11-26"])), rules)
    assert not flags.iloc[0]


def test_rules_load_from_config():
    rules = PeakWeekRules.from_config(
        {
            "thanksgiving_week": True,
            "pre_christmas_week_end": {"month": 12, "first_day": 17, "last_day": 23},
        }
    )
    assert rules.pre_christmas_first_day == 17 and rules.pre_christmas_last_day == 23
