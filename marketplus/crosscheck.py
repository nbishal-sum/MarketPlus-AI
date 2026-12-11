"""Compare saved Yahoo closes against Alpaca's daily bars. Changes no price files.

Writes data/processed/price_crosscheck.csv with one row per ticker.

Run: python -m marketplus.crosscheck
"""

import time

import numpy as np
import pandas as pd
import requests

from marketplus.align import load_prices
from marketplus.config import MARKET_TICKER, PROCESSED_DIR, STUDY_END, STUDY_START, TICKERS
from marketplus.news import load_keys

BARS_URL = "https://data.alpaca.markets/v2/stocks/{ticker}/bars"
CLOSE_TOLERANCE = 0.005  # 0.5%, plus one cent because Alpaca rounds to cents.


def download_bars(session, headers, ticker):
    """Fetch daily split-adjusted closes, matching how Yahoo's Close column is adjusted."""
    params = {
        "timeframe": "1Day",
        "start": STUDY_START,
        "end": STUDY_END,
        "adjustment": "split",
        "feed": "sip",  # The IEX feed covers one exchange only, so its closes differ.
        "limit": 10000,
    }
    bars = []
    while True:
        response = session.get(
            BARS_URL.format(ticker=ticker), headers=headers, params=params, timeout=30
        )
        if response.status_code == 429:  # Shares the limit with the news download.
            time.sleep(5)
            continue
        response.raise_for_status()
        body = response.json()
        bars.extend(body.get("bars") or [])
        if not body.get("next_page_token"):
            break
        params["page_token"] = body["next_page_token"]
    frame = pd.DataFrame(bars)
    # Daily bars are stamped at midnight New York time in UTC, which can read as
    # 04:00 or 05:00 UTC but never crosses into a different calendar date.
    dates = pd.to_datetime(frame["t"].str[:10])
    return pd.DataFrame({"trading_day": dates, "alpaca_close": frame["c"].astype(float)})


def compare(ticker, yahoo, alpaca):
    joined = yahoo[["trading_day", "close"]].merge(alpaca, on="trading_day", how="outer")
    study = joined["trading_day"].between(STUDY_START, STUDY_END)
    joined = joined[study].sort_values("trading_day")
    both = joined.dropna()

    gap = (both["alpaca_close"] - both["close"]).abs()
    allowed = both["close"] * CLOSE_TOLERANCE + 0.01
    # The target depends on direction, so this is the disagreement that matters most.
    yahoo_move = np.sign(both["close"].diff().round(2))
    alpaca_move = np.sign(both["alpaca_close"].diff().round(2))
    moved = yahoo_move.notna()
    return {
        "ticker": ticker,
        "days_compared": len(both),
        "only_one_source": len(joined) - len(both),
        "closes_outside_tolerance": int((gap > allowed).sum()),
        "largest_gap_pct": round((gap / both["close"]).max() * 100, 3),
        "direction_disagreements": int((yahoo_move[moved] != alpaca_move[moved]).sum()),
    }


def main():
    headers = load_keys()
    rows = []
    with requests.Session() as session:
        for ticker in TICKERS + [MARKET_TICKER]:
            alpaca = download_bars(session, headers, ticker)
            rows.append(compare(ticker, load_prices(ticker), alpaca))
    result = pd.DataFrame(rows)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(PROCESSED_DIR / "price_crosscheck.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
