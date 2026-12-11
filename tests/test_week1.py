"""Tests for the leakage-critical parts of week 1. Run: python -m unittest -v"""

import unittest
from unittest import mock

import pandas as pd

from marketplus import news
from marketplus.align import add_target, build_daily
from marketplus.trading_calendar import assign_trading_day, market_closes, parse_available_at


def day_for(created_at):
    closes = market_closes("2023-01-01", "2024-12-31")
    available_at = parse_available_at(pd.Series([created_at]))
    return assign_trading_day(available_at, closes).iloc[0]


class HeadlineDayAssignment(unittest.TestCase):
    def check(self, created_at, expected_day):
        self.assertEqual(day_for(created_at), pd.Timestamp(expected_day), created_at)

    def test_exactly_at_close_stays_on_that_day(self):
        self.check("2023-06-14T20:00:00Z", "2023-06-14")  # 4:00:00 pm EDT

    def test_one_second_after_close_moves_to_next_day(self):
        self.check("2023-06-14T20:00:01Z", "2023-06-15")

    def test_before_the_open_belongs_to_that_day(self):
        self.check("2023-06-14T12:00:00Z", "2023-06-14")

    def test_winter_close_is_a_different_utc_hour(self):
        self.check("2023-01-11T21:00:00Z", "2023-01-11")  # 4:00 pm EST
        self.check("2023-01-11T21:00:01Z", "2023-01-12")
        # 20:30 UTC is after the close in summer but before it in winter.
        self.check("2023-01-11T20:30:00Z", "2023-01-11")
        self.check("2023-06-14T20:30:00Z", "2023-06-15")

    def test_friday_evening_and_weekend_go_to_monday(self):
        self.check("2023-06-16T22:00:00Z", "2023-06-20")  # Monday June 19 is a holiday
        self.check("2023-06-09T22:00:00Z", "2023-06-12")
        self.check("2023-06-10T15:00:00Z", "2023-06-12")
        self.check("2023-06-11T23:00:00Z", "2023-06-12")

    def test_holiday_news_goes_to_next_trading_day(self):
        self.check("2023-12-25T15:00:00Z", "2023-12-26")

    def test_early_close_uses_the_early_time(self):
        # The market closed at 1:00 pm Eastern on 2023-11-24.
        self.check("2023-11-24T18:00:00Z", "2023-11-24")
        self.check("2023-11-24T18:30:00Z", "2023-11-27")

    def test_utc_evening_is_converted_before_choosing_a_day(self):
        # Already June 15 in UTC, but still June 14 in New York, after the close.
        self.check("2023-06-15T01:00:00Z", "2023-06-15")

    def test_missing_time_of_day_counts_as_after_the_close(self):
        self.check("2023-06-14", "2023-06-15")

    def test_unreadable_date_is_missing_not_guessed(self):
        self.assertTrue(pd.isna(day_for(None)))

    def test_after_final_close_is_missing(self):
        closes = market_closes("2023-06-12", "2023-06-14")
        available_at = parse_available_at(pd.Series(["2023-06-14T20:00:01Z"]))
        self.assertTrue(pd.isna(assign_trading_day(available_at, closes).iloc[0]))


class TargetAndDailyTable(unittest.TestCase):
    def prices(self):
        days = pd.to_datetime(["2023-06-12", "2023-06-13", "2023-06-14"])
        return pd.DataFrame(
            {
                "ticker": ["AAA"] * 3 + ["BBB"] * 3,
                "trading_day": list(days) * 2,
                "adj_close": [10.0, 11.0, 11.0, 500.0, 400.0, 450.0],
            }
        )

    def test_target_looks_one_day_ahead_within_ticker(self):
        result = add_target(self.prices())
        self.assertEqual(result["target"].tolist(), [1, 0, 0, 1])

    def test_last_day_of_each_ticker_is_dropped(self):
        result = add_target(self.prices())
        self.assertEqual(result.groupby("ticker").size().tolist(), [2, 2])

    def test_unchanged_price_is_not_up(self):
        result = add_target(self.prices())
        self.assertEqual(result.iloc[1]["target"], 0)

    def test_days_without_headlines_get_zero(self):
        headlines = pd.DataFrame(
            {"ticker": ["AAA", "AAA"], "trading_day": pd.to_datetime(["2023-06-12"] * 2)}
        )
        daily = build_daily(add_target(self.prices()), headlines)
        self.assertEqual(daily["headline_count"].tolist(), [2, 0, 0, 0])


class FakeResponse:
    status_code = 200
    headers = {}

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


class NewsDownload(unittest.TestCase):
    def test_follows_page_tokens_and_queries_aliases(self):
        pages = [
            FakeResponse({"news": [{"id": 1}], "next_page_token": "abc"}),
            FakeResponse({"news": [{"id": 2}], "next_page_token": None}),
        ]
        session = mock.Mock()
        session.get.side_effect = pages
        with mock.patch.object(news.time, "sleep"):
            articles, requests_made = news.download_year(session, {}, "META", 2021)
        self.assertEqual([a["id"] for a in articles], [1, 2])
        self.assertEqual(requests_made, 2)
        self.assertEqual(session.get.call_args.kwargs["params"]["symbols"], "META,FB")

    def test_dropped_connection_is_retried(self):
        session = mock.Mock()
        session.get.side_effect = [
            news.requests.ConnectionError("reset"),
            FakeResponse({"news": [{"id": 1}], "next_page_token": None}),
        ]
        with mock.patch.object(news.time, "sleep"):
            articles, requests_made = news.download_year(session, {}, "AAPL", 2021)
        self.assertEqual(len(articles), 1)
        self.assertEqual(session.get.call_count, 2)

    def test_year_range_runs_past_the_study_to_catch_later_edits(self):
        self.assertEqual(news.year_range(2015)[0], "2015-12-01T00:00:00Z")
        self.assertEqual(news.year_range(2026)[1], "2026-10-30T23:59:59Z")


if __name__ == "__main__":
    unittest.main()
