"""Exchange closing times, and the rule that puts each headline on a trading day."""

import exchange_calendars as xcals
import pandas as pd

from marketplus.config import EXCHANGE, MARKET_TZ


def market_closes(start, end):
    """Return one row per trading day: `trading_day` and its `close` in New York time.

    Comes from an exchange calendar, not a hard-coded 4:00 pm, so early closes
    such as the day after Thanksgiving (1:00 pm) are correct.
    """
    schedule = xcals.get_calendar(EXCHANGE).schedule.loc[start:end]
    return pd.DataFrame(
        {
            "trading_day": pd.DatetimeIndex(schedule.index).tz_localize(None),
            "close": schedule["close"].dt.tz_convert(MARKET_TZ).to_numpy(),
        }
    ).reset_index(drop=True)


def preopen_cutoffs(start, end, minutes_before_open=30):
    """Return one row per trading day with the pre-open decision time in New York time.

    Same shape as market_closes (`trading_day`, `close`), so assign_trading_day
    works unchanged: a headline belongs to the first cutoff at or after it.
    The column is still called `close` only so the two functions are interchangeable.
    """
    schedule = xcals.get_calendar(EXCHANGE).schedule.loc[start:end]
    cutoff = schedule["open"].dt.tz_convert(MARKET_TZ) - pd.Timedelta(minutes=minutes_before_open)
    return pd.DataFrame(
        {
            "trading_day": pd.DatetimeIndex(schedule.index).tz_localize(None),
            "close": cutoff.to_numpy(),
        }
    ).reset_index(drop=True)


def parse_available_at(created_at):
    """Turn raw `created_at` strings into New York timestamps (leakage rules 3 and 4).

    Returns a Series of New York times. A value that cannot be read at all
    comes back as NaT and has no day to be assigned to.
    """
    text = created_at.astype("string")
    parsed = pd.to_datetime(text, format="ISO8601", utc=True, errors="coerce")
    available_at = parsed.dt.tz_convert(MARKET_TZ)

    # Leakage rule 4: a date with no time of day could be from after the close,
    # so assume the worst and push it past the close. Parsing it as midnight
    # would wrongly let it inform that same day's prediction.
    date_only = text.str.fullmatch(r"\d{4}-\d{2}-\d{2}").fillna(False).astype(bool)
    if date_only.any():
        end_of_day = pd.to_datetime(text[date_only]).dt.tz_localize(MARKET_TZ)
        end_of_day = end_of_day + pd.Timedelta(hours=23, minutes=59, seconds=59)
        available_at = available_at.astype(end_of_day.dtype)
        available_at.loc[date_only] = end_of_day
    return available_at


def assign_trading_day(available_at, closes):
    """Return the trading day each timestamp belongs to (leakage rule 2).

    A headline belongs to the first close at or after it, which is the same as
    "after the previous close and at or before this close". After-hours, weekend
    and holiday news therefore lands on the next trading day.

    Timestamps after the final close in `closes` come back as NaT.
    """
    close_times = pd.DatetimeIndex(closes["close"])
    # side="left" keeps a headline stamped exactly at the close on that day, and
    # one a second later goes to the next day. Using "right" would break rule 2.
    positions = close_times.searchsorted(pd.DatetimeIndex(available_at), side="left")

    # reindex gives NaT for any position past the last close.
    assigned = closes["trading_day"].reindex(positions).set_axis(available_at.index)
    # searchsorted puts NaT at the end, so restore missing times explicitly.
    assigned[available_at.isna()] = pd.NaT
    return assigned
