"""Live stock prices for the app, from Alpaca's market-data snapshot endpoint.

Display only. Nothing here feeds the models: they predict from finished
closes, and a price taken in the middle of a session would be a leak.

Chosen over yfinance because the Alpaca keys in .env already work and the free
plan gives real-time trades from the IEX exchange; yfinance quotes are
unofficial and usually about 15 minutes late. IEX carries only a few percent of
US volume, so its last trade can differ by a few cents from the consolidated
price. That limitation belongs in the report.

Run: python -m marketplus.quotes   (prints the current prices once)
"""

import threading
import time

import exchange_calendars as xcals
import pandas as pd
import requests

from marketplus.config import EXCHANGE, MARKET_TICKER, MARKET_TZ, TICKERS
from marketplus.news import load_keys

SNAPSHOT_URL = "https://data.alpaca.markets/v2/stocks/snapshots"
FEED = "iex"  # The free Basic plan allows real-time data only from IEX.
# One call covers all eleven symbols. The app polls every 15 seconds per open
# browser tab; the cache keeps Alpaca at about four calls a minute however many
# tabs are open, far under the Basic plan's 200.
CACHE_SECONDS = 10

_cache = {"at": 0.0, "data": None}
_lock = threading.Lock()
_calendar = None


def exchange_calendar():
    """Built once; constructing an exchange calendar takes about a second."""
    global _calendar
    if _calendar is None:
        _calendar = xcals.get_calendar(EXCHANGE)
    return _calendar


def market_state(now=None):
    """Where the regular session is right now: open, pre-market, after hours or closed.

    Uses the exchange calendar, so holidays and 1:00 pm early closes are right.
    """
    now = now or pd.Timestamp.now(tz=MARKET_TZ)
    cal = exchange_calendar()
    today = now.tz_convert(MARKET_TZ).date().isoformat()
    session = None
    if cal.is_session(today):
        open_, close = cal.session_open(today), cal.session_close(today)
        if open_ <= now < close:
            state = "open"
        elif now < open_:
            state = "pre-market"
        else:
            state = "after hours"
        session = today
    else:
        state = "closed"
    nxt = cal.next_open(now) if state != "open" else None
    return {
        "state": state,
        "session_today": session,  # None on weekends and holidays
        "next_open": nxt.tz_convert(MARKET_TZ).isoformat() if nxt is not None else None,
        "open_today": cal.session_open(today).tz_convert(MARKET_TZ).isoformat() if session else None,
        "close_today": cal.session_close(today).tz_convert(MARKET_TZ).isoformat() if session else None,
    }


def ny_date(text):
    return pd.Timestamp(text).tz_convert(MARKET_TZ).date().isoformat()


def ratio(a, b):
    return a / b - 1 if a and b else None


def parse_snapshot(symbol, snap, market_open):
    """Turn one Alpaca snapshot into the fields the app shows.

    dailyBar is the latest session that has traded and prevDailyBar the one before.
    - Market open: `change` is the live price against yesterday's close.
    - Market closed: `change` is how the last session ended against the one before,
      and `extended_change` is any pre-market or after-hours move since that close.
    """
    trade = snap.get("latestTrade") or {}
    daily = snap.get("dailyBar") or {}
    prev = snap.get("prevDailyBar") or {}
    if not trade.get("p") or not daily.get("t"):
        return None
    price = float(trade["p"])
    day_close, prev_close = daily.get("c"), prev.get("c")
    return {
        "ticker": symbol,
        "price": price,
        "trade_time": pd.Timestamp(trade["t"]).tz_convert(MARKET_TZ).isoformat(),
        "session": ny_date(daily["t"]),  # the session the change refers to
        "previous_close": prev_close,
        "change": ratio(price if market_open else day_close, prev_close),
        "session_close": None if market_open else day_close,
        "extended_change": None if market_open else ratio(price, day_close),
        "day_high": daily.get("h"), "day_low": daily.get("l"),
    }


def fetch_quotes():
    """Call Alpaca once for every stock plus SPY. Raises on network or auth failure."""
    symbols = TICKERS + [MARKET_TICKER]
    response = requests.get(SNAPSHOT_URL, params={"symbols": ",".join(symbols), "feed": FEED},
                            headers=load_keys(), timeout=10)
    if response.status_code != 200:
        # The body never contains the keys, but keep the message short anyway.
        raise RuntimeError(f"Alpaca returned {response.status_code}")
    market = market_state()
    body = response.json()
    quotes = {}
    for symbol in symbols:
        parsed = parse_snapshot(symbol, body.get(symbol) or {}, market["state"] == "open")
        if parsed:
            quotes[symbol] = parsed
    return {"market": market, "quotes": quotes, "source": "Alpaca, IEX feed (real-time)",
            "fetched_at": pd.Timestamp.now(tz=MARKET_TZ).isoformat()}


def get_quotes():
    """Cached for CACHE_SECONDS; on failure, the last good answer is returned marked as stale."""
    with _lock:
        if _cache["data"] and time.time() - _cache["at"] < CACHE_SECONDS:
            return _cache["data"]
        try:
            data = fetch_quotes()
        except (requests.RequestException, RuntimeError, SystemExit) as error:  # load_keys exits if keys are missing
            if _cache["data"]:
                return _cache["data"] | {"stale": True, "error": str(error) or type(error).__name__}
            raise RuntimeError(str(error) or type(error).__name__)
        _cache.update(at=time.time(), data=data)
        return data


if __name__ == "__main__":
    data = fetch_quotes()
    m = data["market"]
    print(f"Market: {m['state']}" + (f", next open {m['next_open'][:16]}" if m["next_open"] else ""))
    for q in data["quotes"].values():
        chg = f"{q['change'] * 100:+.2f}% on {q['session']}" if q["change"] is not None else "no previous close"
        ext = f"  extended {q['extended_change'] * 100:+.2f}%" if q["extended_change"] is not None else ""
        print(f"{q['ticker']:6} {q['price']:>10.2f}  {chg:24}{ext:20}  last trade {q['trade_time'][:19]}")
