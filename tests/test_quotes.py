"""Live prices: which close the change is measured against, and the market state."""

import unittest

import pandas as pd

from marketplus.quotes import market_state, parse_snapshot

SNAP = {
    "latestTrade": {"p": 102.0, "t": "2026-12-10T21:40:00Z"},
    "dailyBar": {"t": "2026-12-10T05:00:00Z", "c": 100.0, "h": 105.0, "l": 99.0},
    "prevDailyBar": {"t": "2026-12-09T05:00:00Z", "c": 80.0},
}


def ny(text):
    return pd.Timestamp(text, tz="America/New_York")


class TestParseSnapshot(unittest.TestCase):
    def test_open_compares_live_price_with_previous_close(self):
        q = parse_snapshot("AAPL", SNAP, market_open=True)
        self.assertAlmostEqual(q["change"], 102 / 80 - 1)
        self.assertIsNone(q["extended_change"])

    def test_closed_shows_session_change_and_extended_move_separately(self):
        q = parse_snapshot("AAPL", SNAP, market_open=False)
        self.assertAlmostEqual(q["change"], 100 / 80 - 1)  # how Dec 10 ended
        self.assertAlmostEqual(q["extended_change"], 102 / 100 - 1)  # after-hours move
        self.assertEqual(q["session"], "2026-12-10")  # UTC midnight-ish bar read as a New York date

    def test_missing_trade_is_skipped(self):
        self.assertIsNone(parse_snapshot("AAPL", {"dailyBar": SNAP["dailyBar"]}, market_open=True))


class TestMarketState(unittest.TestCase):
    def test_regular_day(self):
        self.assertEqual(market_state(ny("2026-12-10 09:00"))["state"], "pre-market")
        self.assertEqual(market_state(ny("2026-12-10 09:30"))["state"], "open")
        self.assertEqual(market_state(ny("2026-12-10 16:00"))["state"], "after hours")

    def test_weekend_and_holiday_are_closed(self):
        self.assertEqual(market_state(ny("2026-12-12 12:00"))["state"], "closed")  # Saturday
        self.assertEqual(market_state(ny("2026-12-25 12:00"))["state"], "closed")  # Christmas

    def test_early_close_comes_from_the_calendar(self):
        # Day after Thanksgiving 2026 closes at 1:00 pm, not 4:00 pm.
        self.assertEqual(market_state(ny("2026-11-27 13:30"))["state"], "after hours")


if __name__ == "__main__":
    unittest.main()
