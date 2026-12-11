"""Leakage tests for the feature code: the future must never change day t's features."""

import unittest

import numpy as np
import pandas as pd

from marketplus.features import (
    PRICE_FEATURES, add_news_features, assign_preopen_days, news_columns, price_features,
    shift_prices_to_preopen,
)

NY = "America/New_York"


def fake_prices(n=80, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    return pd.DataFrame({
        "ticker": "TEST",
        "trading_day": pd.bdate_range("2020-01-01", periods=n),
        "open": close * (1 + rng.normal(0, 0.005, n)),
        "close": close,
        "adj_close": close,
        "volume": rng.integers(1_000, 2_000, n).astype(float),
    })


def fake_headlines(days, scores, ticker="TEST"):
    """One headline per (day, score) pair, published at 10:00 am New York time."""
    return pd.DataFrame({
        "ticker": ticker,
        "id": range(len(days)),
        "headline": "x",
        "trading_day": pd.to_datetime(days),
        "available_at": pd.to_datetime(days).tz_localize(NY) + pd.Timedelta(hours=10),
        "score": scores,
        "p_pos": 0.3, "p_neg": 0.3, "p_neu": 0.4,
        "is_neg": [float(s < -0.5) for s in scores],
        "is_macro": False,
    })


class PriceFeatureTests(unittest.TestCase):
    def test_changing_the_future_does_not_change_the_past(self):
        prices = fake_prices()
        cut = 60
        changed = prices.copy()
        changed.loc[cut + 1 :, ["adj_close", "close", "open"]] *= 3  # wild change after day `cut`
        changed.loc[cut + 1 :, "volume"] *= 5
        cols = [c for c in PRICE_FEATURES if c != "spy_ret_1"]
        a = price_features(prices).loc[:cut, cols]
        b = price_features(changed).loc[:cut, cols]
        pd.testing.assert_frame_equal(a, b)

    def test_targets(self):
        p = price_features(fake_prices(n=10))
        expected = (p["adj_close"].shift(-1) > p["adj_close"]).astype(float)
        self.assertTrue((p["target_close"].iloc[:-1] == expected.iloc[:-1]).all())
        self.assertTrue(np.isnan(p["target_close"].iloc[-1]))
        self.assertTrue((p["target_preopen"] == (p["close"] > p["open"]).astype(float)).all())

    def test_preopen_prices_only_know_yesterday(self):
        p = price_features(fake_prices(n=30))
        p["spy_ret_1"] = 0.0
        shifted = shift_prices_to_preopen(p)
        # Day t's pre-open features equal day t-1's close features.
        self.assertEqual(shifted["ret_1"].iloc[25], p["ret_1"].iloc[24])
        self.assertEqual(shifted["day_of_week"].iloc[25], p["day_of_week"].iloc[25])


class NewsFeatureTests(unittest.TestCase):
    def setUp(self):
        days = pd.bdate_range("2021-01-04", periods=6)
        self.frame = pd.DataFrame({"ticker": "TEST", "trading_day": days})
        self.h = fake_headlines(days[[0, 0, 2, 2, 2, 2, 5]], [0.5, 0.5, -0.5, -0.5, -0.5, -0.5, 0.5])

    def test_no_news_days_are_zero_with_flag(self):
        f = add_news_features(self.frame, self.h, "close")
        day1 = f.iloc[1]
        self.assertEqual(day1["no_news"], 1)
        self.assertEqual(day1["sent_mean"], 0)
        self.assertEqual(day1["headline_count"], 0)

    def test_rolling_sentiment_is_headline_weighted_and_backward(self):
        f = add_news_features(self.frame, self.h, "close")
        # Day 2 window of 3 covers days 0..2: (0.5 + 0.5 - 4 * 0.5) / 6
        self.assertAlmostEqual(f.iloc[2]["sent_roll3"], -1.0 / 6)
        # Day 4 window covers days 2..4 only; day 5's news must not appear.
        self.assertAlmostEqual(f.iloc[4]["sent_roll3"], -0.5)

    def test_leak_shift_moves_tomorrows_news_onto_today(self):
        f = add_news_features(self.frame, self.h, "close", news_shift=-1)
        self.assertEqual(f.iloc[1]["sent_mean"], -0.5)  # day 2's news on day 1
        self.assertTrue(f.iloc[5][news_columns("close")].isna().all())


class PreopenDayTests(unittest.TestCase):
    def test_nine_am_cutoff(self):
        stamps = [
            "2023-04-17 20:00",  # Monday evening: overnight news for Tuesday
            "2023-04-18 08:59",  # Tuesday before 9:00: Tuesday, overnight
            "2023-04-18 09:00",  # exactly at the cutoff: still Tuesday
            "2023-04-18 09:01",  # after the cutoff: Wednesday, not overnight
            "2023-04-18 15:00",  # during Tuesday's session: Wednesday
        ]
        h = pd.DataFrame({
            "id": range(5),
            "available_at": pd.to_datetime(stamps).tz_localize(NY),
            # The close-setup day each would get (rule 2 with the 4:00 pm close).
            "trading_day": pd.to_datetime(["2023-04-18"] * 5),
        })
        out = assign_preopen_days(h)
        days = out["trading_day"].dt.strftime("%Y-%m-%d").tolist()
        self.assertEqual(days, ["2023-04-18", "2023-04-18", "2023-04-18", "2023-04-19", "2023-04-19"])
        self.assertEqual(out["overnight"].tolist(), [True, True, True, False, False])


if __name__ == "__main__":
    unittest.main()


class BigMoveTests(unittest.TestCase):
    def test_volatility_features_ignore_today(self):
        from marketplus.bigmove import VOL_FEATURES, volatility_frame

        prices = fake_prices(n=120)
        prices["high"], prices["low"] = prices["close"] * 1.01, prices["close"] * 0.99
        changed = prices.copy()
        cut = 100
        changed.loc[cut:, ["adj_close", "close", "high", "low"]] *= 1.5  # today's move is huge
        a = volatility_frame(prices).loc[: cut, VOL_FEATURES]
        b = volatility_frame(changed).loc[: cut, VOL_FEATURES]
        # Day `cut`'s features must not see day `cut`'s price.
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(volatility_frame(changed).loc[cut, "target_big"], 1.0)
