"""Calendar rules for our own ``is_peak_shopping_week`` flag.

Walmart's ``IsHoliday`` marks the week that *contains* a holiday date. For Christmas that is the
week after the shopping peak, so we keep that flag unchanged and add a second flag for the weeks
when shoppers actually spend the most. Both are known in advance, so neither leaks the future.

A week is identified by its end date and covers the 7 days ending on that date.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class PeakWeekRules:
    thanksgiving_week: bool = True
    pre_christmas_month: int = 12
    pre_christmas_first_day: int = 18
    pre_christmas_last_day: int = 24

    @classmethod
    def from_config(cls, cfg: dict) -> PeakWeekRules:
        pre = cfg.get("pre_christmas_week_end", {})
        return cls(
            thanksgiving_week=bool(cfg.get("thanksgiving_week", True)),
            pre_christmas_month=int(pre.get("month", 12)),
            pre_christmas_first_day=int(pre.get("first_day", 18)),
            pre_christmas_last_day=int(pre.get("last_day", 24)),
        )


def thanksgiving_date(year: int) -> dt.date:
    """US Thanksgiving: the fourth Thursday of November."""
    nov_first = dt.date(year, 11, 1)
    first_thursday = 1 + (3 - nov_first.weekday()) % 7  # Monday=0 ... Thursday=3
    return dt.date(year, 11, first_thursday + 21)


def peak_shopping_week_flags(week_end: pd.Series, rules: PeakWeekRules) -> pd.Series:
    """True for weeks (given by their end date) that are peak holiday shopping weeks."""
    d = pd.to_datetime(week_end)
    flags = (
        (d.dt.month == rules.pre_christmas_month)
        & (d.dt.day >= rules.pre_christmas_first_day)
        & (d.dt.day <= rules.pre_christmas_last_day)
    )
    if rules.thanksgiving_week:
        thanksgiving = d.dt.year.map(lambda y: pd.Timestamp(thanksgiving_date(int(y))))
        days_after = (d - thanksgiving).dt.days
        flags |= days_after.between(0, 6)  # the 7-day week ending on d contains Thanksgiving
    return flags.astype(bool)
