"""Download daily prices from Yahoo Finance into data/raw/prices/, one CSV per ticker.

Run: python -m marketplus.prices [--tickers AAPL SPY] [--force]
"""

import argparse
import time

import pandas as pd
import yfinance as yf

from marketplus.config import MARKET_TICKER, PRICE_START, RAW_PRICES_DIR, STUDY_END, TICKERS
from marketplus.trading_calendar import market_closes

COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def download_ticker(ticker):
    # yfinance treats `end` as exclusive, so ask for the day after the study ends.
    end = (pd.Timestamp(STUDY_END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    frame = yf.download(
        ticker,
        start=PRICE_START,
        end=end,
        auto_adjust=False,  # Keep both Close and Adj Close, as the raw record.
        multi_level_index=False,
        progress=False,
    )
    return frame[COLUMNS]


def check_prices(ticker, frame, session_days):
    """Print anything that would silently damage later stages."""
    dates = pd.DatetimeIndex(frame.index)
    missing = session_days.difference(dates)
    extra = dates.difference(session_days)
    bad_values = int((frame[["Open", "High", "Low", "Close", "Adj Close"]] <= 0).sum().sum())
    nulls = int(frame.isna().sum().sum())
    print(
        f"{ticker:6} rows={len(frame)} {dates.min().date()} to {dates.max().date()} "
        f"missing_days={len(missing)} extra_days={len(extra)} "
        f"nulls={nulls} non_positive={bad_values}"
    )
    if len(missing):
        print(f"       first missing: {[str(d.date()) for d in missing[:5]]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="+", default=TICKERS + [MARKET_TICKER])
    parser.add_argument("--force", action="store_true", help="replace existing files")
    args = parser.parse_args()

    RAW_PRICES_DIR.mkdir(parents=True, exist_ok=True)
    closes = market_closes(PRICE_START, STUDY_END)
    session_days = pd.DatetimeIndex(closes["trading_day"])

    for ticker in args.tickers:
        path = RAW_PRICES_DIR / f"{ticker}.csv"
        if path.exists() and not args.force:
            frame = pd.read_csv(path, index_col="Date", parse_dates=["Date"])
        else:
            frame = download_ticker(ticker)
            if frame.empty:
                print(f"{ticker:6} NO DATA RETURNED")
                continue
            frame.to_csv(path, index_label="Date")
            time.sleep(1)  # Be polite to an unofficial endpoint.
        check_prices(ticker, frame, session_days)


if __name__ == "__main__":
    main()
