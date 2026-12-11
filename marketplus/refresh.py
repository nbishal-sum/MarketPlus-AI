"""Bring prices and news up to now and make live predictions. Run by hand.

The study (2016 to 2026-09-30) stays frozen: nothing under data/raw or
data/processed is changed except the FinBERT score cache, which only grows.
Everything new goes to data/live/.

Models are trained on the study period only (all labeled rows up to
2026-09-30, with the tuned settings), then:
  - every day after the study is predicted, giving a live track record on
    days the models never saw;
  - the next session gets a fresh prediction in both setups.

For the pre-open prediction, run this after 9:00 am New York time and before
the 9:30 open, so the overnight news is included.

Run: python -m marketplus.refresh
     python -m marketplus.refresh --track-only   (rebuild the big-move record, no downloads)
"""

import json
import time

import pandas as pd
import requests
import yfinance as yf

from marketplus.align import align_headlines, load_prices
from marketplus.config import DATA_DIR, MARKET_TICKER, MARKET_TZ, NEWS_SYMBOLS, PRICE_START, PROCESSED_DIR, STUDY_END, TICKERS
from marketplus.predict import get_models
from marketplus.features import build_features, feature_sets, load_scored_headlines, MACRO_PATTERN
from marketplus.news import PAGE_SIZE, SECONDS_BETWEEN_REQUESTS, get_page, load_keys, load_raw_news
from marketplus.trading_calendar import market_closes

LIVE_DIR = DATA_DIR / "live"
LIVE_PRICES = LIVE_DIR / "prices"
LIVE_NEWS = LIVE_DIR / "news"
# Alpaca filters on updated_at, so start a little before the study ends to
# catch articles written in late September and edited later.
LIVE_NEWS_START = "2026-09-01T00:00:00Z"
SCORES_FILE = PROCESSED_DIR / "sentiment_scores.csv"
# Our saved Benzinga history ends with the download on 2026-10-30. After that,
# Alpaca only serves news from a different provider (fiscal.ai) at about a third
# of the volume, so news features after this date differ from the training data.
SOURCE_CHANGE = "2026-10-31"


def now_ny():
    return pd.Timestamp.now(tz=MARKET_TZ)


def calendar(now):
    """Closes up to a few weeks ahead, and the sessions already finished."""
    closes = market_closes(PRICE_START, (now + pd.Timedelta(days=30)).strftime("%Y-%m-%d"))
    finished = closes[closes["close"] <= now]
    upcoming = closes[closes["close"] > now]
    return closes, finished, upcoming.iloc[0]


PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def download_prices(ticker, last_finished_day, attempts=3):
    """One ticker's daily prices up to the last finished close, retried; raises if unusable.

    yfinance returns a half-formed row for a session in progress; using it as a
    close would be a leak, so anything after the last finished close is dropped.
    """
    end = (last_finished_day + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    problem = "unknown"
    for attempt in range(attempts):
        try:
            frame = yf.download(ticker, start=PRICE_START, end=end, auto_adjust=False,
                                multi_level_index=False, progress=False)
            frame = frame[PRICE_COLUMNS]
            frame = frame[frame.index <= last_finished_day]
            if len(frame) and pd.notna(frame["Close"].iloc[-1]):
                return frame
            problem = "empty download"
        except Exception as error:  # network errors, Yahoo format changes
            problem = type(error).__name__
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(problem)


def refresh_prices(last_finished_day):
    """Download daily prices. A failed ticker keeps its previous file, never an empty one."""
    LIVE_PRICES.mkdir(parents=True, exist_ok=True)
    warnings = []
    for ticker in TICKERS + [MARKET_TICKER]:
        try:
            frame = download_prices(ticker, last_finished_day)
        except RuntimeError as error:
            warnings.append(f"{ticker} prices not updated ({error}); kept the previous file")
            continue
        if frame.index.max() < last_finished_day:
            warnings.append(f"{ticker} prices end on {frame.index.max().date()}, not {last_finished_day.date()}")
        frame.to_csv(LIVE_PRICES / f"{ticker}.csv", index_label="Date")
        time.sleep(1)  # Be polite to an unofficial endpoint.
    print(f"Prices: through {last_finished_day.date()}" + (f", {len(warnings)} warning(s)" if warnings else ""))
    return warnings


def download_news(session, headers, ticker):
    params = {"symbols": NEWS_SYMBOLS[ticker], "start": LIVE_NEWS_START, "limit": PAGE_SIZE,
              "sort": "asc", "include_content": "false"}
    articles = []
    while True:
        body, _ = get_page(session, headers, params)
        articles.extend(body.get("news") or [])
        token = body.get("next_page_token")
        if not token:
            return articles
        params["page_token"] = token
        time.sleep(SECONDS_BETWEEN_REQUESTS)


def refresh_news():
    """Download every article updated since LIVE_NEWS_START, one file per stock.

    A file is replaced only after its download finished, so a failure keeps the previous news.
    """
    LIVE_NEWS.mkdir(parents=True, exist_ok=True)
    headers = load_keys()
    total, warnings = 0, []
    with requests.Session() as session:
        for ticker in TICKERS:
            try:
                articles = download_news(session, headers, ticker)
            except (Exception, SystemExit) as error:  # get_page gives up with SystemExit
                warnings.append(f"{ticker} news not updated ({type(error).__name__}); kept the previous file")
                continue
            with (LIVE_NEWS / f"{ticker}.jsonl").open("w") as handle:
                for article in articles:
                    handle.write(json.dumps(article) + "\n")
            total += len(articles)
    print(f"News: {total} stock-articles updated since {LIVE_NEWS_START[:10]}")
    return warnings


def load_live_news(ticker):
    path = LIVE_NEWS / f"{ticker}.jsonl"
    rows = [json.loads(line) for line in path.open()] if path.exists() else []
    frame = pd.DataFrame(rows, columns=["id", "headline", "created_at", "updated_at", "symbols", "source"])
    frame.insert(0, "ticker", ticker)
    return frame


def all_headlines(closes):
    """Study headlines plus live ones, one row per stock per article, with days."""
    news = []
    for ticker in TICKERS:
        news += [load_raw_news(ticker), load_live_news(ticker)]
    news = pd.concat(news, ignore_index=True).drop_duplicates(["ticker", "id"])
    h = align_headlines(news, closes)
    return h[h["trading_day"].notna()]


def score_new(h):
    """Score only headlines never scored before; the cache file only grows."""
    from marketplus.sentiment import BATCH_SIZE, load_model, pick_device, score_batch

    done = set(pd.read_csv(SCORES_FILE, usecols=["id"])["id"])
    todo = h.drop_duplicates("id")
    todo = todo[~todo["id"].isin(done)]
    print(f"FinBERT: {len(todo)} new headlines to score")
    if todo.empty:
        return
    device = pick_device()
    tokenizer, model, label_index = load_model(device)
    out = []
    for start in range(0, len(todo), BATCH_SIZE):
        chunk = todo.iloc[start : start + BATCH_SIZE]
        scores = score_batch(chunk["headline"].fillna("").astype(str).tolist(), tokenizer, model, label_index, device)
        scores.insert(0, "id", chunk["id"].to_numpy())
        out.append(scores)
    pd.concat(out).to_csv(SCORES_FILE, mode="a", header=False, index=False)


def scored(h):
    scores = pd.read_csv(SCORES_FILE).drop_duplicates("id")
    h = h.merge(scores, on="id", how="inner")
    h["is_neg"] = (h["p_neg"] > h[["p_pos", "p_neu"]].max(axis=1)).astype(float)
    h["is_macro"] = h["headline"].fillna("").str.lower().str.contains(MACRO_PATTERN, regex=True)
    return h


def live_prices(next_day):
    """Live prices plus one empty row per stock for the next session.

    The empty row is where the pre-open prediction lives: its features come
    from the last close, and its open and close are not known yet.
    """
    stocks = pd.concat([load_prices(t, LIVE_PRICES) for t in TICKERS], ignore_index=True)
    spy = load_prices(MARKET_TICKER, LIVE_PRICES)
    blank = pd.DataFrame({"ticker": TICKERS, "trading_day": next_day})
    stocks = pd.concat([stocks, blank], ignore_index=True).sort_values(["ticker", "trading_day"])
    return stocks.reset_index(drop=True), spy


def bigmove_track(h, prices, last_day, next_day):
    """Big-move warnings for every day after the study, next to what happened.

    Same saved models and the same fixed level cut-offs as the app, so each row
    is exactly the warning the app would have shown that morning.
    """
    from sklearn.metrics import roc_auc_score
    from marketplus.bigmove import BIG_MULTIPLE, MODELS as BIG_SETS, VOL_FEATURES, build_bigmove_features
    from marketplus.predict import BIG_MODEL, bigmove_levels, get_bigmove_models, move_level

    horizon = next_day.strftime("%Y-%m-%d")
    f = build_bigmove_features(headlines=h, prices=prices, start="2016-01-01", end=horizon)
    f = f[(f["trading_day"] > STUDY_END) & (f["trading_day"] <= next_day)].dropna(subset=VOL_FEATURES).copy()
    models = get_bigmove_models()  # trained on the frozen study period only, so live days are unseen
    for name, cols in BIG_SETS.items():
        f[f"prob_{name}"] = models[name].predict(f[cols])
    lv = bigmove_levels()  # cut-offs fixed from 2021-2026 test predictions, never from live days
    prob = f[f"prob_{BIG_MODEL}"]
    f["level"] = [move_level(p, lv) for p in prob]  # same rule the app shows
    f["big_threshold"] = BIG_MULTIPLE * f["typical_move"]
    keep = ["ticker", "trading_day", "level", "prob_A", "prob_B", "prob_C", "typical_move", "big_threshold", "move", "target", "headline_count"]
    f[keep].to_csv(LIVE_DIR / "bigmove_live.csv", index=False)

    known = f[f["target"].notna()].copy()
    known["period"] = (known["trading_day"] >= SOURCE_CHANGE).map({False: "Benzinga news", True: "after source change"})
    track = {}
    print("\nBig-move live track record (Model %s levels):" % BIG_MODEL)
    for period, g in list(known.groupby("period")) + [("all live days", known)]:
        by_level = {k: {"n": int((g["level"] == k).sum()),
                        "big_rate": float(g.loc[g["level"] == k, "target"].mean()) if (g["level"] == k).any() else None}
                    for k in ["big", "normal", "calm"]}
        aucs = {n: round(float(roc_auc_score(g["target"], g[f"prob_{n}"])), 4) for n in BIG_SETS}
        track[period] = {"n": len(g), "first": str(g["trading_day"].min().date()), "last": str(g["trading_day"].max().date()),
                         "base_rate": float(g["target"].mean()), "auc": aucs, "levels": by_level}
        print(f"  {period:20} {len(g):4} stock-days, big-move share {g['target'].mean():.3f}, ROC-AUC {aucs}")
        print("    " + ", ".join(f"{k}: {v['n']} days, {v['big_rate']:.3f} big" if v["big_rate"] is not None else f"{k}: 0 days"
                                for k, v in by_level.items()))
    return track


def track_only():
    """Rebuild the big-move track record from files already on disk; no downloads."""
    status = json.loads((LIVE_DIR / "status.json").read_text())
    last_day, next_day = pd.Timestamp(status["last_close"]), pd.Timestamp(status["next_session"])
    closes = market_closes(PRICE_START, (next_day + pd.Timedelta(days=30)).strftime("%Y-%m-%d"))
    h = scored(all_headlines(closes))
    h["available_at"] = pd.to_datetime(h["available_at"], utc=True).dt.tz_convert(MARKET_TZ)
    h = h[h["available_at"] <= pd.Timestamp(status["refreshed_at"])]  # same cut as the original refresh
    status["bigmove_track"] = bigmove_track(h, live_prices(next_day), last_day, next_day)
    (LIVE_DIR / "status.json").write_text(json.dumps(status, indent=2))


def main():
    now = now_ny()
    closes, finished, upcoming = calendar(now)
    last_day = finished["trading_day"].iloc[-1]
    next_day = upcoming["trading_day"]
    print(f"Now {now:%Y-%m-%d %H:%M} New York. Last close {last_day.date()}, next session {next_day.date()}")

    warnings = refresh_prices(last_day) + refresh_news()
    h = all_headlines(closes)
    score_new(h)
    h = scored(h)
    h["available_at"] = pd.to_datetime(h["available_at"], utc=True).dt.tz_convert(MARKET_TZ)
    h = h[h["available_at"] <= now]  # nothing from the future, by construction

    prices = live_prices(next_day)
    rows, horizon = [], next_day.strftime("%Y-%m-%d")
    for setup in ["close", "preopen"]:
        feats = build_features(setup, headlines=h, prices=prices, start="2016-01-01", end=horizon)
        after = feats[feats["trading_day"] > STUDY_END].copy()
        if setup == "close":
            after = after[after["trading_day"] <= last_day]  # the blank row has no close-setup features
        # Saved models, trained on the frozen study period only, so every live day is unseen.
        models = get_models(setup)
        for name, cols in feature_sets(setup).items():
            after[f"prob_{name}"] = models[name].predict(after[cols])
        after["setup"] = setup
        rows.append(after[["setup", "ticker", "trading_day", "target", "trade_ret", "headline_count",
                           "sent_mean", "mkt_sent", "macro_sent", "adj_close", "prob_A", "prob_B", "prob_C"]])

    live = pd.concat(rows, ignore_index=True)
    live.to_csv(LIVE_DIR / "predictions_live.csv", index=False)
    recent = h[h["trading_day"] > pd.Timestamp(STUDY_END) - pd.Timedelta(days=60)]
    recent[["ticker", "id", "headline", "available_at", "trading_day", "p_pos", "p_neg", "p_neu", "score"]] \
        .to_csv(LIVE_DIR / "headlines_live.csv", index=False)
    status = {
        "refreshed_at": now.isoformat(),
        "last_close": str(last_day.date()),
        "next_session": str(next_day.date()),
        "news_through": h["available_at"].max().isoformat(),
        "preopen_final": bool(now.time() >= pd.Timestamp("09:00").time() and now.date() == next_day.date()),
        "warnings": warnings,
    }
    (LIVE_DIR / "status.json").write_text(json.dumps(status, indent=2))

    from sklearn.metrics import roc_auc_score

    known = live[live["target"].notna()].copy()
    known["period"] = (known["trading_day"] >= SOURCE_CHANGE).map({False: "Benzinga news", True: "after source change"})
    track = {}
    print("\nLive track record (days after the study, models never saw them):")
    for (setup, period), g in known.groupby(["setup", "period"]):
        aucs = {n: round(float(roc_auc_score(g["target"], g[f"prob_{n}"])), 4) for n in "ABC"}
        track[f"{setup} | {period}"] = {"n": len(g), "first": str(g["trading_day"].min().date()),
                                        "last": str(g["trading_day"].max().date()), "auc": aucs,
                                        "headlines_per_stock_day": round(float(g["headline_count"].mean()), 2)}
        print(f"  {setup:8} {period:20} {len(g):4} stock-days, ROC-AUC {aucs}, "
              f"{g['headline_count'].mean():.1f} headlines per stock-day")
    status["track_record"] = track
    status["source_change"] = SOURCE_CHANGE
    status["bigmove_track"] = bigmove_track(h, prices, last_day, next_day)
    (LIVE_DIR / "status.json").write_text(json.dumps(status, indent=2))
    for w in warnings:
        print(f"WARNING: {w}")
    print("\nNext predictions:")
    nxt = live[live["target"].isna()]
    print(nxt[["setup", "ticker", "trading_day", "prob_A", "prob_B", "prob_C"]].round(3).to_string(index=False))
    print(f"\nPre-open prediction final: {status['preopen_final']} (final only when run after 9:00 am on {next_day.date()})")


if __name__ == "__main__":
    import sys

    track_only() if "--track-only" in sys.argv else main()
