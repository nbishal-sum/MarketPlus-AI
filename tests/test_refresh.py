"""The refresh must never replace good data with a failed download."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from marketplus import refresh

DAY = pd.Timestamp("2026-12-07")


def good_frame(last=DAY):
    idx = pd.bdate_range(end=last, periods=3)
    return pd.DataFrame({c: [1.0, 2.0, 3.0] for c in refresh.PRICE_COLUMNS}, index=idx)


class PriceRefreshTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        patcher = mock.patch.object(refresh, "LIVE_PRICES", self.dir)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        for t in ["sleep"]:
            p = mock.patch.object(refresh.time, t)
            p.start()
            self.addCleanup(p.stop)

    def test_failed_download_keeps_previous_file(self):
        (self.dir / "AAPL.csv").write_text("previous")
        with mock.patch.object(refresh.yf, "download", side_effect=ConnectionError), \
                mock.patch.object(refresh, "TICKERS", ["AAPL"]), mock.patch.object(refresh, "MARKET_TICKER", "SPY"):
            warnings = refresh.refresh_prices(DAY)
        self.assertEqual((self.dir / "AAPL.csv").read_text(), "previous")
        self.assertEqual(len(warnings), 2)  # AAPL and SPY
        self.assertIn("kept the previous file", warnings[0])

    def test_empty_download_is_rejected(self):
        empty = good_frame().iloc[0:0]
        with mock.patch.object(refresh.yf, "download", return_value=empty):
            with self.assertRaises(RuntimeError):
                refresh.download_prices("AAPL", DAY)

    def test_unfinished_session_is_dropped(self):
        # A row for a session still in progress must never be used as a close.
        with mock.patch.object(refresh.yf, "download", return_value=good_frame(DAY + pd.Timedelta(days=1))):
            frame = refresh.download_prices("AAPL", DAY)
        self.assertEqual(frame.index.max(), DAY)

    def test_retry_then_success(self):
        with mock.patch.object(refresh.yf, "download", side_effect=[ConnectionError, good_frame()]):
            self.assertEqual(len(refresh.download_prices("AAPL", DAY)), 3)


class NewsRefreshTests(unittest.TestCase):
    def test_failed_ticker_keeps_previous_news(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "AAPL.jsonl").write_text('{"id": 1}\n')
            with mock.patch.object(refresh, "LIVE_NEWS", d), mock.patch.object(refresh, "TICKERS", ["AAPL"]), \
                    mock.patch.object(refresh, "load_keys", return_value={}), \
                    mock.patch.object(refresh, "download_news", side_effect=SystemExit("Gave up")):
                warnings = refresh.refresh_news()
            self.assertEqual((d / "AAPL.jsonl").read_text(), '{"id": 1}\n')
            self.assertEqual(len(warnings), 1)


if __name__ == "__main__":
    unittest.main()
