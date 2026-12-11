"""Join prices and news into one table with a row per stock per trading day.

Writes data/processed/headlines.csv (one row per stock per headline) and
data/processed/daily.csv (one row per stock per trading day).

Run: python -m marketplus.align [--tickers AAPL] [--year 2023]
"""

import argparse

import pandas as pd

from marketplus.config import PRICE_START, PROCESSED_DIR, RAW_PRICES_DIR, STUDY_END, TICKERS
from marketplus.news import load_raw_news
from marketplus.trading_calendar import assign_trading_day, market_closes, parse_available_at


def load_prices(ticker, directory=RAW_PRICES_DIR):
    frame = pd.read_csv(directory / f"{ticker}.csv", parse_dates=["Date"])
    frame = frame.rename(
        columns={
            "Date": "trading_day",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )
    frame.insert(0, "ticker", ticker)
    return frame.sort_values("trading_day").reset_index(drop=True)


def add_target(prices):
    """Target is 1 if the next trading day's adjusted close is higher, else 0."""
    prices = prices.sort_values(["ticker", "trading_day"]).copy()
    # Group by ticker so one stock's last day never reads another stock's first day.
    next_close = prices.groupby("ticker")["adj_close"].shift(-1)
    prices["target"] = (next_close > prices["adj_close"]).astype(int)
    # The last day of each ticker has no next close, so it has no target.
    return prices[next_close.notna()].reset_index(drop=True)


def align_headlines(news, closes):
    """Attach `available_at` and `trading_day` to each headline.

    Uses `created_at` only. `updated_at` can be later than the close it would
    be compared to, so using it would misdate a headline.
    """
    news = news.copy()
    news["available_at"] = parse_available_at(news["created_at"])
    news["trading_day"] = assign_trading_day(news["available_at"], closes)
    return news


def build_daily(prices, headlines):
    """Add a headline count to the price table. Missing days become 0, not NaN."""
    counts = headlines.groupby(["ticker", "trading_day"]).size().rename("headline_count")
    daily = prices.merge(counts.reset_index(), on=["ticker", "trading_day"], how="left")
    daily["headline_count"] = daily["headline_count"].fillna(0).astype(int)
    return daily


def print_year_counts(headlines):
    """Headlines per stock per year. A gap before 2022 for META means the alias failed."""
    years = headlines["trading_day"].dt.year.rename("year")
    print(headlines.groupby(["ticker", years]).size().unstack(fill_value=0).to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="+", default=TICKERS)
    parser.add_argument("--year", type=int, help="keep one year, for the first small run")
    args = parser.parse_args()

    closes = market_closes(PRICE_START, STUDY_END)
    prices = add_target(pd.concat([load_prices(ticker) for ticker in args.tickers]))
    news = pd.concat([load_raw_news(ticker) for ticker in args.tickers], ignore_index=True)
    headlines = align_headlines(news, closes)

    unreadable = int(headlines["available_at"].isna().sum())
    after_study = int((headlines["available_at"].notna() & headlines["trading_day"].isna()).sum())
    print(f"Headlines: {len(headlines)} ({unreadable} unreadable dates, {after_study} after study)")
    headlines = headlines[headlines["trading_day"].notna()]

    if args.year:
        prices = prices[prices["trading_day"].dt.year == args.year]
        headlines = headlines[headlines["trading_day"].dt.year == args.year]

    daily = build_daily(prices, headlines)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    headlines.to_csv(PROCESSED_DIR / "headlines.csv", index=False)
    daily.to_csv(PROCESSED_DIR / "daily.csv", index=False)

    print(f"Daily table: {len(daily)} rows, {daily['ticker'].nunique()} stocks")
    print(f"Stock-days with no headlines: {(daily['headline_count'] == 0).mean():.1%}")
    print_year_counts(headlines)


if __name__ == "__main__":
    main()
