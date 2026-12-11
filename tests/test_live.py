"""Tests for the live layer: the app's labels and the live track record must be honest.

The data checks run against the files the refresh wrote and are skipped when
those files are missing (for example on a fresh clone without data/).
"""

import unittest

import pandas as pd

from marketplus import predict
from marketplus.config import DATA_DIR, PROCESSED_DIR, STUDY_END

LIVE = DATA_DIR / "live" / "bigmove_live.csv"
LEVELS = {"low": 0.26, "high": 0.43}


class MoveLevelTests(unittest.TestCase):
    def test_cut_offs(self):
        self.assertEqual(predict.move_level(0.43, LEVELS), "big")  # boundary counts as big
        self.assertEqual(predict.move_level(0.4299, LEVELS), "normal")
        self.assertEqual(predict.move_level(0.26, LEVELS), "calm")  # boundary counts as calm
        self.assertEqual(predict.move_level(0.2601, LEVELS), "normal")


class DirectionHistoryTests(unittest.TestCase):
    def setUp(self):
        bins = pd.DataFrame({"lo": [0.40, 0.50, 0.52], "hi": [0.50, 0.52, 0.60], "up": [0.49, 0.52, 0.53], "n": [10, 10, 10]})
        self.saved = predict._cache.get("direction_bins")
        predict._cache["direction_bins"] = (bins, 0.51)

    def tearDown(self):
        predict._cache.pop("direction_bins")
        if self.saved is not None:
            predict._cache["direction_bins"] = self.saved

    def test_lookup(self):
        self.assertEqual(predict.direction_history(0.45)["up_rate"], 0.49)
        self.assertEqual(predict.direction_history(0.50)["up_rate"], 0.49)  # upper edge belongs to its bin
        self.assertEqual(predict.direction_history(0.51)["up_rate"], 0.52)

    def test_outside_the_test_range_uses_end_bins(self):
        self.assertEqual(predict.direction_history(0.10)["up_rate"], 0.49)
        self.assertEqual(predict.direction_history(0.90)["up_rate"], 0.53)


@unittest.skipUnless(LIVE.exists() and (PROCESSED_DIR / "predictions_bigmove.csv").exists(), "live files not present")
class LiveTrackRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.live = pd.read_csv(LIVE, parse_dates=["trading_day"])
        cls.test = pd.read_csv(PROCESSED_DIR / "predictions_bigmove.csv", parse_dates=["trading_day"])

    def test_live_days_are_after_the_study(self):
        # The saved models were trained on study rows only, so every live row is unseen.
        self.assertTrue((self.live["trading_day"] > pd.Timestamp(STUDY_END)).all())

    def test_cut_offs_come_from_test_years_only(self):
        # Levels are fixed from walk-forward test predictions, never from live outcomes.
        self.assertTrue((self.test["trading_day"] <= pd.Timestamp(STUDY_END)).all())
        lv = predict.bigmove_levels()
        prob = self.test["prob_" + predict.BIG_MODEL]
        self.assertAlmostEqual(lv["high"], prob.quantile(0.8))
        self.assertAlmostEqual(lv["low"], prob.quantile(0.2))

    def test_each_logged_level_matches_the_rule(self):
        lv = predict.bigmove_levels()
        expected = [predict.move_level(p, lv) for p in self.live["prob_" + predict.BIG_MODEL]]
        self.assertEqual(self.live["level"].tolist(), expected)

    def test_outcome_matches_definition(self):
        done = self.live[self.live["target"].notna()]
        self.assertTrue(((done["move"] > done["big_threshold"]).astype(float) == done["target"]).all())

    def test_only_the_next_session_is_unscored(self):
        open_rows = self.live[self.live["target"].isna()]
        self.assertLessEqual(open_rows["trading_day"].nunique(), 1)
        if len(open_rows):
            self.assertEqual(open_rows["trading_day"].iloc[0], self.live["trading_day"].max())
