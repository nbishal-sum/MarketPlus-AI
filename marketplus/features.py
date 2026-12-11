"""Build the feature tables for both timing setups.

Setup "close" (the original research design):
    Decide at the close of day t. News from the previous close to this close.
    Prices up to this close. Target: close of t+1 above close of t.

Setup "preopen" (the practical trading design):
    Decide at 9:00 am on day t, 30 minutes before the open. News from the
    previous trading day's 9:00 am cutoff to this one. Prices up to the close
    of t-1 only. Target: close of t above open of t (buy at open, sell at close).

Feature sets (same in both setups):
    A: price only
    B: A + the stock's own news sentiment
    C: B + market, sector and macro sentiment, and sentiment/volume surprise

Writes data/processed/features_close.csv and data/processed/features_preopen.csv.

Run: python -m marketplus.features
"""

import numpy as np
import pandas as pd

from marketplus.align import load_prices
from marketplus.config import MARKET_TICKER, NEWS_START, PROCESSED_DIR, STUDY_END, STUDY_START, TICKERS
from marketplus.trading_calendar import assign_trading_day, preopen_cutoffs

PRICE_FEATURES = [
    "ret_1", "ret_2", "ret_5", "ret_10", "ret_20",
    "vol_20", "volume_rel_20", "rsi_14", "dist_ma20", "dist_ma50",
    "spy_ret_1", "day_of_week",
]
SENTIMENT_FEATURES = [
    "sent_mean", "headline_count", "neg_share", "sent_std",
    "sent_roll3", "sent_roll5", "no_news",
]
# Only in the pre-open setup: the part of the window after the previous close.
OVERNIGHT_FEATURES = ["on_sent_mean", "on_count"]
CONTEXT_FEATURES = [
    "mkt_sent", "mkt_count", "sector_sent", "macro_sent", "macro_count",
    "sent_surprise", "count_surprise",
]

SECTORS = {
    "tech": ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"],
    "other": ["WMT", "XOM", "JPM"],
}
# Headlines about the economy, policy and markets as a whole. Chosen from domain
# knowledge before looking at any results, and fixed.
MACRO_PATTERN = (
    r"\b(fed|fomc|powell|inflation|cpi|ppi|interest rates?|rate hikes?|rate cuts?|recession|gdp|"
    r"jobs report|payrolls|unemployment|tariffs?|trade war|sanctions?|war|election|treasury|"
    r"yields?|stock market today|s&p 500|nasdaq|dow|futures|opec|oil prices)\b"
)


def feature_sets(setup):
    sentiment = SENTIMENT_FEATURES + (OVERNIGHT_FEATURES if setup == "preopen" else [])
    return {
        "A": PRICE_FEATURES,
        "B": PRICE_FEATURES + sentiment,
        "C": PRICE_FEATURES + sentiment + CONTEXT_FEATURES,
    }


def news_columns(setup):
    """Every column that comes from headlines; the leak check shifts all of them."""
    return feature_sets(setup)["C"][len(PRICE_FEATURES):]


def features_file(setup):
    return PROCESSED_DIR / f"features_{setup}.csv"


# ---------------------------------------------------------------- prices

def rsi(close, window=14):
    """Wilder-style RSI using simple rolling means of gains and losses."""
    change = close.diff()
    gain = change.clip(lower=0).rolling(window).mean()
    loss = (-change.clip(upper=0)).rolling(window).mean()
    return 100 - 100 / (1 + gain / loss)


def price_features(prices):
    """Price features for one ticker, as known at the close of each day.

    Every window ends at that day's close, never later. Also adds both targets.
    """
    p = prices.sort_values("trading_day").copy()
    close = p["adj_close"]  # Returns come from the adjusted close (splits, dividends).
    for k in [1, 2, 5, 10, 20]:
        # pct_change looks backward: close[t] / close[t-k] - 1.
        p[f"ret_{k}"] = close.pct_change(k, fill_method=None)
    p["vol_20"] = p["ret_1"].rolling(20).std()
    p["volume_rel_20"] = p["volume"] / p["volume"].rolling(20).mean()
    p["rsi_14"] = rsi(close)
    p["dist_ma20"] = close / close.rolling(20).mean() - 1
    p["dist_ma50"] = close / close.rolling(50).mean() - 1
    p["day_of_week"] = p["trading_day"].dt.day_of_week

    next_close = close.shift(-1)
    # Close setup target uses t+1 only. The last day has no t+1, so it stays NaN
    # (kept for the app's live prediction, never trained or tested on).
    p["target_close"] = np.where(next_close.notna(), (next_close > close).astype(float), np.nan)
    # Pre-open target: did day t close above its own open? Raw open and close
    # share one adjustment factor within a day, so raw prices give the same answer.
    p["target_preopen"] = np.where(p["close"].notna() & p["open"].notna(), (p["close"] > p["open"]).astype(float), np.nan)
    p["intraday_ret"] = p["close"] / p["open"] - 1  # for the trading simulation
    p["next_intraday_ret"] = p["intraday_ret"].shift(-1)
    p["next_close_ret"] = next_close / close - 1
    return p


def shift_prices_to_preopen(p):
    """At 9:00 am on day t, the latest known close is t-1, so use yesterday's values.

    The day of week stays as day t's, because the calendar is known in advance.
    """
    p = p.sort_values("trading_day").copy()
    lagged = [c for c in PRICE_FEATURES if c != "day_of_week"]
    # Shift within one ticker so no stock reads another stock's prices.
    p[lagged] = p.groupby("ticker")[lagged].shift(1)
    return p


# ---------------------------------------------------------------- news

def load_scored_headlines():
    """One row per stock per headline, with FinBERT scores and close-setup day."""
    h = pd.read_csv(
        PROCESSED_DIR / "headlines.csv",
        usecols=["ticker", "id", "headline", "available_at", "trading_day"],
        parse_dates=["trading_day"],
    )
    scores = pd.read_csv(PROCESSED_DIR / "sentiment_scores.csv").drop_duplicates("id")
    h = h.merge(scores, on="id", how="inner")
    h["available_at"] = pd.to_datetime(h["available_at"], utc=True).dt.tz_convert("America/New_York")
    # A headline counts as negative when FinBERT's top label is negative.
    h["is_neg"] = (h["p_neg"] > h[["p_pos", "p_neu"]].max(axis=1)).astype(float)
    h["is_macro"] = h["headline"].fillna("").str.lower().str.contains(MACRO_PATTERN, regex=True)
    return h


def assign_preopen_days(h, end=STUDY_END):
    """Re-assign each headline to the first 9:00 am cutoff at or after it.

    Same rule as the close setup, only with a different cutoff time.
    `close_day` keeps the close-setup day: a headline is "overnight" when it came
    after the previous close, which is when both setups give it the same day.
    """
    cutoffs = preopen_cutoffs(NEWS_START, end)
    h = h.rename(columns={"trading_day": "close_day"})
    h["trading_day"] = assign_trading_day(h["available_at"], cutoffs)
    h["overnight"] = h["trading_day"] == h["close_day"]
    return h[h["trading_day"].notna()]


def daily_sentiment(h):
    """Aggregate a stock's own headlines to one row per stock per trading day."""
    return (
        h.groupby(["ticker", "trading_day"])
        .agg(
            sent_sum=("score", "sum"),
            headline_count=("score", "size"),
            sent_mean=("score", "mean"),
            neg_share=("is_neg", "mean"),
            sent_std=("score", "std"),
        )
        .reset_index()
    )


def overnight_sentiment(h):
    on = h[h["overnight"]]
    return (
        on.groupby(["ticker", "trading_day"])
        .agg(on_sent_mean=("score", "mean"), on_count=("score", "size"))
        .reset_index()
    )


def context_sentiment(h):
    """Market, macro and sector mood per trading day, from all ten stocks' headlines.

    An article tagged to several of our stocks appears once per stock; market and
    macro use each article once.
    """
    unique = h.drop_duplicates("id")
    market = unique.groupby("trading_day").agg(mkt_sent=("score", "mean"), mkt_count=("score", "size"))
    macro = unique[unique["is_macro"]].groupby("trading_day").agg(
        macro_sent=("score", "mean"), macro_count=("score", "size")
    )
    days = market.join(macro, how="left").reset_index()

    sector_rows = []
    for members in SECTORS.values():
        for ticker in members:
            peers = [m for m in members if m != ticker]
            # Peers' headlines that are not also tagged to this stock, so sector
            # mood is separate from the stock's own news.
            own_ids = set(h.loc[h["ticker"] == ticker, "id"])
            peer = h[h["ticker"].isin(peers) & ~h["id"].isin(own_ids)].drop_duplicates("id")
            s = peer.groupby("trading_day")["score"].mean().rename("sector_sent").reset_index()
            s["ticker"] = ticker
            sector_rows.append(s)
    return days, pd.concat(sector_rows, ignore_index=True)


def rolling_by_ticker(f, col, window, how):
    return f.groupby("ticker")[col].transform(lambda s: getattr(s.rolling(window, min_periods=1), how)())


def add_news_features(frame, h, setup, news_shift=0):
    """Join every news feature onto the price rows and fill days with no news.

    news_shift=-1 is the deliberate leak used by the leak check: each row then
    sees the NEXT trading day's headlines. Normal runs use 0.
    """
    f = frame.merge(daily_sentiment(h), on=["ticker", "trading_day"], how="left")
    # No headlines means no information: features 0 and the no-news flag set to 1
    # (the default agreed in CLAUDE.md).
    f["no_news"] = f["headline_count"].isna().astype(int)
    for col in ["sent_sum", "headline_count", "sent_mean", "neg_share", "sent_std"]:
        f[col] = f[col].fillna(0)  # sent_std: one headline has no spread.

    if setup == "preopen":
        f = f.merge(overnight_sentiment(h), on=["ticker", "trading_day"], how="left")
        f[OVERNIGHT_FEATURES] = f[OVERNIGHT_FEATURES].fillna(0)

    days, sectors = context_sentiment(h)
    f = f.merge(days, on="trading_day", how="left").merge(sectors, on=["ticker", "trading_day"], how="left")
    for col in ["mkt_sent", "mkt_count", "macro_sent", "macro_count", "sector_sent"]:
        f[col] = f[col].fillna(0)

    f = f.sort_values(["ticker", "trading_day"]).reset_index(drop=True)
    # Rolling windows stay inside one ticker and end at day t.
    for window in [3, 5]:
        total = rolling_by_ticker(f, "sent_sum", window, "sum")
        count = rolling_by_ticker(f, "headline_count", window, "sum")
        # Headline-weighted mean over the window; 0 when the window has no news.
        f[f"sent_roll{window}"] = np.where(count > 0, total / count.replace(0, 1), 0.0)

    # Surprise: today against the stock's own previous 20 days. shift(1) keeps
    # today out of its own baseline.
    g = f.groupby("ticker")
    base_mean = g["sent_mean"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    base_std = g["sent_mean"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).std())
    f["sent_surprise"] = ((f["sent_mean"] - base_mean) / base_std.replace(0, np.nan)).fillna(0).clip(-5, 5)
    log_count = np.log1p(f["headline_count"])
    count_base = log_count.groupby(f["ticker"]).transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    f["count_surprise"] = (log_count - count_base).fillna(0)

    if news_shift:
        # Leak check only: pull later days' news back onto day t, within each ticker.
        cols = news_columns(setup)
        f[cols] = f.groupby("ticker")[cols].shift(news_shift)
    return f.drop(columns=["sent_sum"])


# ---------------------------------------------------------------- tables

def load_study_prices():
    """Ten stocks plus SPY from data/raw/prices (the frozen study download)."""
    return pd.concat([load_prices(t) for t in TICKERS], ignore_index=True), load_prices(MARKET_TICKER)


def build_features(setup="close", news_shift=0, headlines=None, prices=None, start=STUDY_START, end=STUDY_END):
    """Feature table for one setup.

    `prices` is an optional (stocks, spy) pair; the live refresh passes newer
    prices this way. `headlines` must already be scored and carry close-setup days.
    """
    stocks, spy = load_study_prices() if prices is None else prices
    spy = spy.sort_values("trading_day")
    spy = spy.assign(spy_ret_1=spy["adj_close"].pct_change(fill_method=None))[["trading_day", "spy_ret_1"]]
    frames = [price_features(g) for _, g in stocks.groupby("ticker")]
    prices = pd.concat(frames, ignore_index=True).merge(spy, on="trading_day", how="left")

    h = load_scored_headlines() if headlines is None else headlines
    if setup == "preopen":
        prices = shift_prices_to_preopen(prices)
        h = assign_preopen_days(h, end)
    feats = add_news_features(prices, h, setup, news_shift)
    feats["target"] = feats[f"target_{setup}"]
    # Return earned by acting on the prediction, for the trading simulation only.
    feats["trade_ret"] = feats["intraday_ret"] if setup == "preopen" else feats["next_close_ret"]

    in_range = feats["trading_day"].between(start, end)
    keep = ["ticker", "trading_day", "open", "adj_close", "target", "trade_ret"] + feature_sets(setup)["C"]
    return feats.loc[in_range, keep].reset_index(drop=True)


def describe(feats, setup):
    labeled = feats["target"].notna()
    print(f"\n[{setup}] {len(feats)} rows ({labeled.sum()} with a target), "
          f"{feats['trading_day'].min().date()} to {feats['trading_day'].max().date()}")
    print(f"Share of up targets: {feats.loc[labeled, 'target'].mean():.3f}   "
          f"no-news stock-days: {feats['no_news'].mean():.1%}")
    cols = feature_sets(setup)["C"]
    missing = feats[cols].isna().sum()
    print("Missing values:", missing[missing > 0].to_dict() if missing.any() else "none")
    print(feats[news_columns(setup)].describe().T[["mean", "std", "min", "max"]].round(3).to_string())


def main():
    h = load_scored_headlines()
    for setup in ["close", "preopen"]:
        feats = build_features(setup, headlines=h)
        feats.to_csv(features_file(setup), index=False)
        describe(feats, setup)


if __name__ == "__main__":
    main()
