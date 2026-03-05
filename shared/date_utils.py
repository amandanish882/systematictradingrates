"""
Date and day-count utilities for rates curve construction and swap pricing.

Supports standard market conventions:
- ACT/360: actual days / 360 (USD money market, SOFR)
- ACT/365: actual days / 365 (some bond markets)
- 30/360: 30-day months / 360 (USD swap fixed leg)
- ACT/ACT: actual days / actual days in year (Treasury bonds)
"""

import datetime
from enum import Enum
from typing import List, Optional

import numpy as np


class DayCountConvention(Enum):
    """Day count conventions used in rates markets."""
    ACT_360 = "ACT/360"
    ACT_365 = "ACT/365"
    THIRTY_360 = "30/360"
    ACT_ACT = "ACT/ACT"


# --- US Federal Holidays (simplified, no observed-date shifting) ----------

def _us_holidays(year: int) -> set:
    """Return set of US federal holiday dates for a given year."""
    holidays = set()
    # New Year's Day
    holidays.add(datetime.date(year, 1, 1))
    # MLK Day: 3rd Monday of January
    holidays.add(_nth_weekday(year, 1, 0, 3))
    # Presidents' Day: 3rd Monday of February
    holidays.add(_nth_weekday(year, 2, 0, 3))
    # Memorial Day: last Monday of May
    holidays.add(_last_weekday(year, 5, 0))
    # Juneteenth
    holidays.add(datetime.date(year, 6, 19))
    # Independence Day
    holidays.add(datetime.date(year, 7, 4))
    # Labor Day: 1st Monday of September
    holidays.add(_nth_weekday(year, 9, 0, 1))
    # Columbus Day: 2nd Monday of October
    holidays.add(_nth_weekday(year, 10, 0, 2))
    # Veterans Day
    holidays.add(datetime.date(year, 11, 11))
    # Thanksgiving: 4th Thursday of November
    holidays.add(_nth_weekday(year, 11, 3, 4))
    # Christmas Day
    holidays.add(datetime.date(year, 12, 25))
    return holidays


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> datetime.date:
    """Return the n-th occurrence of *weekday* (0=Mon) in the given month."""
    first = datetime.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + datetime.timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> datetime.date:
    """Return the last occurrence of *weekday* (0=Mon) in the given month."""
    if month == 12:
        last_day = datetime.date(year + 1, 1, 1) - datetime.timedelta(days=1)
    else:
        last_day = datetime.date(year, month + 1, 1) - datetime.timedelta(days=1)
    offset = (last_day.weekday() - weekday) % 7
    return last_day - datetime.timedelta(days=offset)


_HOLIDAY_CACHE: dict = {}


def _get_holidays(year: int) -> set:
    if year not in _HOLIDAY_CACHE:
        _HOLIDAY_CACHE[year] = _us_holidays(year)
    return _HOLIDAY_CACHE[year]


def is_business_day(d: datetime.date) -> bool:
    """Check if a date is a US business day (weekday and not a federal holiday)."""
    if d.weekday() >= 5:
        return False
    return d not in _get_holidays(d.year)


def next_business_day(d: datetime.date) -> datetime.date:
    """Return the next business day on or after *d*."""
    while not is_business_day(d):
        d += datetime.timedelta(days=1)
    return d


def modified_following(d: datetime.date) -> datetime.date:
    """Modified Following business day convention.

    Move forward to the next business day, unless it crosses a month boundary,
    in which case move backward.
    """
    adjusted = next_business_day(d)
    if adjusted.month != d.month:
        adjusted = d
        while not is_business_day(adjusted):
            adjusted -= datetime.timedelta(days=1)
    return adjusted


# --- Day Count Fractions ---------------------------------------------------

def year_fraction(
    d1: datetime.date,
    d2: datetime.date,
    convention: DayCountConvention = DayCountConvention.ACT_360,
) -> float:
    """Compute the year fraction between two dates under a day-count convention.

    Parameters
    ----------
    d1 : start date (accrual start)
    d2 : end date (accrual end)
    convention : day count convention

    Returns
    -------
    float : year fraction (e.g. 0.25 for ~3 months under ACT/360)
    """
    if isinstance(d1, str):
        d1 = datetime.date.fromisoformat(d1)
    if isinstance(d2, str):
        d2 = datetime.date.fromisoformat(d2)

    if convention == DayCountConvention.ACT_360:
        return (d2 - d1).days / 360.0

    if convention == DayCountConvention.ACT_365:
        return (d2 - d1).days / 365.0

    if convention == DayCountConvention.ACT_ACT:
        return (d2 - d1).days / _days_in_year(d1, d2)

    if convention == DayCountConvention.THIRTY_360:
        return _thirty_360(d1, d2)

    raise ValueError(f"Unknown convention: {convention}")


def _days_in_year(d1: datetime.date, d2: datetime.date) -> float:
    """Average days in year for ACT/ACT spanning potentially multiple years."""
    if d1.year == d2.year:
        return 366.0 if _is_leap(d1.year) else 365.0
    # Weighted average across years spanned
    total_days = (d2 - d1).days
    if total_days == 0:
        return 365.0
    years = range(d1.year, d2.year + 1)
    return sum(366.0 if _is_leap(y) else 365.0 for y in years) / len(years)


def _is_leap(year: int) -> bool:
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)


def _thirty_360(d1: datetime.date, d2: datetime.date) -> float:
    """US 30/360 day count fraction."""
    y1, m1, day1 = d1.year, d1.month, min(d1.day, 30)
    y2, m2, day2 = d2.year, d2.month, d2.day
    if day1 == 30 and day2 == 31:
        day2 = 30
    return (360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)) / 360.0


# --- Schedule Generation ---------------------------------------------------

def generate_schedule(
    start: datetime.date,
    end: datetime.date,
    frequency: int = 2,
    business_day_adjust: bool = True,
) -> List[datetime.date]:
    """Generate a payment schedule between start and end dates.

    Parameters
    ----------
    start : accrual start date
    end : maturity date
    frequency : payments per year (1=annual, 2=semi, 4=quarterly, 12=monthly)
    business_day_adjust : apply modified following convention

    Returns
    -------
    list of payment dates (does NOT include the start date)
    """
    if isinstance(start, str):
        start = datetime.date.fromisoformat(start)
    if isinstance(end, str):
        end = datetime.date.fromisoformat(end)

    months_per_period = 12 // frequency
    dates = []
    current = start
    while True:
        month = current.month + months_per_period
        year = current.year + (month - 1) // 12
        month = ((month - 1) % 12) + 1
        day = min(start.day, _days_in_month(year, month))
        current = datetime.date(year, month, day)
        if current >= end:
            dates.append(end if business_day_adjust else end)
            break
        if business_day_adjust:
            dates.append(modified_following(current))
        else:
            dates.append(current)
    return dates


def _days_in_month(year: int, month: int) -> int:
    if month == 12:
        return (datetime.date(year + 1, 1, 1) - datetime.date(year, 12, 1)).days
    return (datetime.date(year, month + 1, 1) - datetime.date(year, month, 1)).days


def tenor_to_years(tenor: str) -> float:
    """Convert a tenor string like '3M', '1Y', '10Y' to a year fraction."""
    tenor = tenor.strip().upper()
    if tenor.endswith("D"):
        return int(tenor[:-1]) / 365.0
    if tenor.endswith("W"):
        return int(tenor[:-1]) * 7 / 365.0
    if tenor.endswith("M"):
        return int(tenor[:-1]) / 12.0
    if tenor.endswith("Y"):
        return float(tenor[:-1])
    raise ValueError(f"Cannot parse tenor: {tenor}")


def years_to_date(
    valuation_date: datetime.date, years: float
) -> datetime.date:
    """Convert a year fraction to a calendar date from the valuation date."""
    if isinstance(valuation_date, str):
        valuation_date = datetime.date.fromisoformat(valuation_date)
    return valuation_date + datetime.timedelta(days=int(round(years * 365.25)))
