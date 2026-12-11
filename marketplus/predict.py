"""On-demand predictions for the app: saved models, explanations and what-if headlines.

Models are trained once on the frozen study period (2016 to 2026-09-30) with
the tuned settings and saved under data/models/. They never see live days, so
the live track record stays honest.

A prediction uses the latest data written by `python -m marketplus.refresh`.
A what-if headline is scored by FinBERT and placed inside the news window of
the prediction (just before the cutoff), then every feature is rebuilt with the
same code as the study, so nothing is approximated.

Run: python -m marketplus.predict NVDA [--setup preopen] [--headline "..."]
"""

import argparse
import json

import lightgbm as lgb
import pandas as pd

from marketplus.config import DATA_DIR, MARKET_TZ, PROCESSED_DIR, STUDY_END, TICKERS
from marketplus.evaluate import labeled, make_model
from marketplus.features import MACRO_PATTERN, build_features, feature_sets, features_file
from marketplus.trading_calendar import market_closes, preopen_cutoffs

MODELS_DIR = DATA_DIR / "models"
LIVE_DIR = DATA_DIR / "live"
SETUPS = ["preopen", "close"]

DESCRIPTIONS = {
    "ret_1": "return over the last day", "ret_2": "return over 2 days", "ret_5": "return over 5 days",
    "ret_10": "return over 10 days", "ret_20": "return over 20 days", "vol_20": "20-day volatility",
    "volume_rel_20": "volume vs its 20-day average", "rsi_14": "RSI (14 days)",
    "dist_ma20": "distance from 20-day average price", "dist_ma50": "distance from 50-day average price",
    "spy_ret_1": "S&P 500 (SPY) return last day", "day_of_week": "day of the week",
    "sent_mean": "average sentiment of the stock's headlines", "headline_count": "number of headlines",
    "neg_share": "share of negative headlines", "sent_std": "disagreement between headlines",
    "sent_roll3": "sentiment over 3 days", "sent_roll5": "sentiment over 5 days", "no_news": "no news at all",
    "on_sent_mean": "overnight sentiment", "on_count": "overnight headline count",
    "mkt_sent": "market-wide sentiment", "mkt_count": "market-wide headline count",
    "sector_sent": "sector peers' sentiment", "macro_sent": "macro news sentiment (Fed, rates, tariffs...)",
    "macro_count": "number of macro headlines", "sent_surprise": "sentiment vs the stock's normal",
    "count_surprise": "news volume vs the stock's normal",
}

_cache = {}


# ---------------------------------------------------------------- models

def model_path(setup, name):
    return MODELS_DIR / f"{setup}_{name}.txt"


def train_and_save(setup):
    """Train A, B and C on every labeled study row with the tuned settings."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    study = labeled(pd.read_csv(features_file(setup), parse_dates=["trading_day"]))
    # Study rows only: the live days stay unseen by construction.
    study = study[study["trading_day"] <= STUDY_END]
    tuned = json.loads((PROCESSED_DIR / f"params_{setup}.json").read_text())
    for name, cols in feature_sets(setup).items():
        model = make_model(tuned[name]["params"]).fit(study[cols], study["target"])
        model.booster_.save_model(str(model_path(setup, name)))
    print(f"Saved models for {setup} to {MODELS_DIR}")


def get_models(setup):
    key = ("models", setup)
    if key not in _cache:
        if not all(model_path(setup, n).exists() for n in "ABC"):
            train_and_save(setup)
        _cache[key] = {n: lgb.Booster(model_file=str(model_path(setup, n))) for n in "ABC"}
    return _cache[key]


# ---------------------------------------------------------------- FinBERT

def score_text(text):
    """FinBERT score for one headline, loading the model once."""
    from marketplus.sentiment import load_model, pick_device, score_batch

    if "finbert" not in _cache:
        device = pick_device()
        _cache["finbert"] = (*load_model(device), device)
    tokenizer, model, label_index, device = _cache["finbert"]
    row = score_batch([text], tokenizer, model, label_index, device).iloc[0]
    probs = {"positive": float(row["p_pos"]), "negative": float(row["p_neg"]), "neutral": float(row["p_neu"])}
    return {"score": float(row["score"]), "label": max(probs, key=probs.get), **probs}


# ---------------------------------------------------------------- live context

def clear_cache():
    """Forget loaded data after a refresh. Models and FinBERT stay loaded."""
    for key in [k for k in _cache if k == "context"]:
        del _cache[key]


def context():
    """Latest prices and scored headlines, as written by the last refresh."""
    if "context" in _cache:
        return _cache["context"]
    from marketplus.refresh import live_prices

    status_file = LIVE_DIR / "status.json"
    if not status_file.exists():
        raise RuntimeError("No live data yet. Run the refresh first.")
    status = json.loads(status_file.read_text())
    next_day = pd.Timestamp(status["next_session"])
    last_day = pd.Timestamp(status["last_close"])

    stocks, spy = live_prices(next_day)
    # 50-day averages and 20-day windows need history; a year is plenty and fast.
    since = next_day - pd.Timedelta(days=400)
    stocks, spy = stocks[stocks["trading_day"] >= since], spy[spy["trading_day"] >= since]

    h = pd.read_csv(LIVE_DIR / "headlines_live.csv", parse_dates=["trading_day"])
    h["available_at"] = pd.to_datetime(h["available_at"], utc=True).dt.tz_convert(MARKET_TZ)
    h["is_neg"] = (h["p_neg"] > h[["p_pos", "p_neu"]].max(axis=1)).astype(float)
    h["is_macro"] = h["headline"].fillna("").str.lower().str.contains(MACRO_PATTERN, regex=True)

    closes = market_closes(str(last_day.date()), str(last_day.date()))
    cutoffs = preopen_cutoffs(str(next_day.date()), str(next_day.date()))
    _cache["context"] = {
        "status": status, "next_day": next_day, "last_day": last_day, "prices": (stocks, spy), "headlines": h,
        # Each prediction's news window ends here (rule 2 for the close setup,
        # the 9:00 am cutoff for the pre-open setup).
        "window_end": {"close": closes["close"].iloc[0], "preopen": cutoffs["close"].iloc[0]},
    }
    return _cache["context"]


def what_if_row(ctx, ticker, setup, text, scored):
    """A user's headline, placed one minute before this prediction's cutoff."""
    at = ctx["window_end"][setup] - pd.Timedelta(minutes=1)
    # Close-setup day by rule 2: before the close of `last_day` for the close
    # setup; for the pre-open setup it is overnight news, before next day's close.
    close_day = ctx["last_day"] if setup == "close" else ctx["next_day"]
    return pd.DataFrame([{
        "ticker": ticker, "id": -1, "headline": text, "available_at": at, "trading_day": close_day,
        "p_pos": scored["positive"], "p_neg": scored["negative"], "p_neu": scored["neutral"], "score": scored["score"],
        "is_neg": float(scored["label"] == "negative"),
        "is_macro": bool(pd.Series([text.lower()]).str.contains(MACRO_PATTERN, regex=True).iloc[0]),
    }])


def feature_row(ctx, ticker, setup, extra=None):
    h = ctx["headlines"] if extra is None else pd.concat([ctx["headlines"], extra], ignore_index=True)
    day = ctx["next_day"] if setup == "preopen" else ctx["last_day"]
    feats = build_features(setup, headlines=h, prices=ctx["prices"], start=str(day.date()), end=str(ctx["next_day"].date()))
    row = feats[(feats["ticker"] == ticker) & (feats["trading_day"] == day)]
    if row.empty:
        raise RuntimeError(f"No feature row for {ticker} on {day.date()}")
    return row, day


def explain(booster, row, cols, top=6):
    """Exact per-feature contributions (SHAP values, in log-odds) from LightGBM."""
    contrib = booster.predict(row[cols], pred_contrib=True)[0]
    items = [
        {"feature": c, "description": DESCRIPTIONS.get(c, c), "value": float(row[c].iloc[0]), "effect": float(contrib[i])}
        for i, c in enumerate(cols)
    ]
    return sorted(items, key=lambda d: abs(d["effect"]), reverse=True)[:top]


def window_headlines(ctx, ticker, setup, day):
    h = ctx["headlines"]
    h = h[h["ticker"] == ticker]
    end = ctx["window_end"][setup]
    if setup == "close":
        start = end - pd.Timedelta(days=5)
        h = h[(h["trading_day"] == day) & (h["available_at"] > start)]
    else:
        prev = preopen_cutoffs(str((day - pd.Timedelta(days=10)).date()), str(day.date()))
        start = prev["close"].iloc[-2]  # previous session's 9:00 am cutoff
        h = h[(h["available_at"] > start) & (h["available_at"] <= end)]
    h = h.sort_values("available_at", ascending=False).head(25)
    labels = h[["p_pos", "p_neg", "p_neu"]].to_numpy().argmax(axis=1)
    return [
        {"headline": r.headline, "available_at": r.available_at.strftime("%Y-%m-%d %H:%M"), "score": float(r.score),
         "label": ["positive", "negative", "neutral"][k]}
        for r, k in zip(h.itertuples(), labels)
    ]


def predict(ticker, setup="preopen", headline=None):
    ticker = ticker.upper()
    if ticker not in TICKERS or setup not in SETUPS:
        raise ValueError("Unknown stock or setup")
    ctx = context()
    models = get_models(setup)
    sets = feature_sets(setup)

    row, day = feature_row(ctx, ticker, setup)
    out = {
        "ticker": ticker, "setup": setup, "trading_day": str(day.date()),
        "news_window_end": ctx["window_end"][setup].strftime("%Y-%m-%d %H:%M"),
        "refreshed_at": ctx["status"]["refreshed_at"],
        "question": (f"Will {ticker} close above its open on {day.date()}?" if setup == "preopen"
                     else f"Will {ticker} close higher on {ctx['next_day'].date()} than on {day.date()}?"),
        "models": {}, "headlines": window_headlines(ctx, ticker, setup, day),
    }
    for name, cols in sets.items():
        out["models"][name] = {"prob": float(models[name].predict(row[cols])[0]), "explain": explain(models[name], row, cols)}

    if headline:
        scored = score_text(headline)
        extra = what_if_row(ctx, ticker, setup, headline, scored)
        row2, _ = feature_row(ctx, ticker, setup, extra)
        out["what_if"] = {"headline": headline, **scored, "models": {}}
        for name, cols in sets.items():
            prob = float(models[name].predict(row2[cols])[0])
            out["what_if"]["models"][name] = {"prob": prob, "change": prob - out["models"][name]["prob"]}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ticker")
    parser.add_argument("--setup", choices=SETUPS, default="preopen")
    parser.add_argument("--headline")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    if args.retrain:
        for s in SETUPS:
            train_and_save(s)
    print(json.dumps(predict(args.ticker, args.setup, args.headline), indent=2))


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- plain English for the app

COMPANY_NAMES = {
    "AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Alphabet (Google)", "AMZN": "Amazon", "TSLA": "Tesla",
    "NVDA": "NVIDIA", "META": "Meta Platforms", "WMT": "Walmart", "XOM": "Exxon Mobil", "JPM": "JPMorgan Chase",
}
# The headline call for end users. Model B uses the stock's own news tone; Model C
# leans on headline counts, which dropped when Alpaca changed news provider.
CALL_MODEL = "B"
CALL_SETUP = "preopen"


def mood(score):
    if score > 0.15:
        return "positive"
    if score < -0.15:
        return "negative"
    return "mostly neutral"


def reason_text(feature, value):
    """One plain sentence describing a feature's current value."""
    days = {0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday", 4: "Friday"}
    if feature.startswith("ret_"):
        k = int(feature.split("_")[1])
        return f"The stock moved {value:+.1%} over the last {'day' if k == 1 else f'{k} days'}"
    texts = {
        "vol_20": lambda v: f"Daily price swings have averaged {v:.1%} recently",
        "volume_rel_20": lambda v: f"Trading volume is {v:.1f}× its usual level",
        "rsi_14": lambda v: f"Momentum (RSI) is {v:.0f} out of 100",
        "dist_ma20": lambda v: f"The price is {v:+.1%} away from its 20-day average",
        "dist_ma50": lambda v: f"The price is {v:+.1%} away from its 50-day average",
        "spy_ret_1": lambda v: f"The overall market moved {v:+.1%} in the last session",
        "day_of_week": lambda v: f"The session is a {days.get(int(v), 'weekday')}",
        "sent_mean": lambda v: f"Recent company news is {mood(v)}",
        "headline_count": lambda v: f"{int(v)} company headlines in the latest news window",
        "neg_share": lambda v: f"{v:.0%} of company headlines are negative",
        "sent_std": lambda v: "Headlines about the company disagree" if v > 0.4 else "Headlines about the company broadly agree",
        "sent_roll3": lambda v: f"Company news over the last 3 days is {mood(v)}",
        "sent_roll5": lambda v: f"Company news over the last week is {mood(v)}",
        "no_news": lambda v: "There is no company news" if v else "There is fresh company news",
        "on_sent_mean": lambda v: f"Overnight company news is {mood(v)}",
        "on_count": lambda v: f"{int(v)} company headlines came out overnight",
        "mkt_sent": lambda v: f"News across the market is {mood(v)}",
        "mkt_count": lambda v: f"{int(v)} market headlines in the latest window",
        "sector_sent": lambda v: f"News about similar companies is {mood(v)}",
        "macro_sent": lambda v: f"Economic news (Fed, rates, trade) is {mood(v)}",
        "macro_count": lambda v: f"{int(v)} economic headlines in the latest window",
        "sent_surprise": lambda v: "Company news is more positive than usual" if v > 0 else "Company news is more negative than usual",
        "count_surprise": lambda v: "There is more news than usual" if v > 0 else "There is less news than usual",
    }
    return texts.get(feature, lambda v: f"{feature} = {v:.3f}")(value)


def confidence(prob):
    """How far from a coin flip. Labels kept modest: tested skill is small."""
    gap = abs(prob - 0.5)
    return "low" if gap < 0.03 else "medium" if gap < 0.07 else "higher"


def direction_history(prob):
    """How often stocks really closed above their open on test days with a similar forecast.

    Raw probabilities are slightly overconfident, so the app shows this honest rate.
    Bins are quintiles of Model B's 2021-2026 walk-forward test probabilities
    (about 2,900 stock-days each), chosen over deciles so each rate is stable.
    """
    if "direction_bins" not in _cache:
        p = pd.read_csv(PROCESSED_DIR / f"predictions_{CALL_SETUP}.csv")[["prob_" + CALL_MODEL, "target"]]
        p["bin"] = pd.qcut(p["prob_" + CALL_MODEL], 5, labels=False)
        g = p.groupby("bin").agg(lo=("prob_" + CALL_MODEL, "min"), hi=("prob_" + CALL_MODEL, "max"),
                                 up=("target", "mean"), n=("target", "size"))
        _cache["direction_bins"] = (g.reset_index(drop=True), float(p["target"].mean()))
    bins, base = _cache["direction_bins"]
    i = int((bins["hi"] < prob).sum().clip(0, len(bins) - 1))  # live probs outside the test range use the end bins
    row = bins.iloc[i]
    return {"up_rate": float(row["up"]), "n": int(row["n"]), "base_rate": base}


def simple_call(ticker):
    """Everything the home and stock pages need, in plain words."""
    full = predict(ticker, CALL_SETUP)
    m = full["models"][CALL_MODEL]
    prob = m["prob"]
    heads = full["headlines"]
    counts = {k: sum(h["label"] == k for h in heads) for k in ["positive", "negative", "neutral"]}
    avg = sum(h["score"] for h in heads) / len(heads) if heads else 0.0
    reasons = [
        {"text": reason_text(e["feature"], e["value"]), "direction": "up" if e["effect"] > 0 else "down"}
        for e in m["explain"][:3]
    ]
    return {
        "ticker": ticker, "name": COMPANY_NAMES[ticker], "session": full["trading_day"],
        "call": "up" if prob >= 0.5 else "down", "prob": prob, "confidence": confidence(prob),
        "news": {"mood": mood(avg) if heads else "no news", "count": len(heads), **counts},
        "reasons": reasons, "refreshed_at": full["refreshed_at"],
        "move": bigmove_outlook(ticker), "history": direction_history(prob),
    }


# ---------------------------------------------------------------- big-move outlook

BIG_MODEL = "B"  # same choice as the direction call: stock news, robust to the news-volume drop


def get_bigmove_models():
    from marketplus.bigmove import MODELS as BIG_SETS

    if ("bigmove",) not in _cache:
        if not all((MODELS_DIR / f"bigmove_{n}.txt").exists() for n in BIG_SETS):
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            study = labeled(pd.read_csv(PROCESSED_DIR / "features_bigmove.csv", parse_dates=["trading_day"]))
            study = study[study["trading_day"] <= STUDY_END]  # live days stay unseen
            tuned = json.loads((PROCESSED_DIR / "params_bigmove.json").read_text())
            for n, cols in BIG_SETS.items():
                make_model(tuned[n]["params"]).fit(study[cols], study["target"]).booster_.save_model(str(MODELS_DIR / f"bigmove_{n}.txt"))
        _cache[("bigmove",)] = {n: lgb.Booster(model_file=str(MODELS_DIR / f"bigmove_{n}.txt")) for n in BIG_SETS}
    return _cache[("bigmove",)]


def bigmove_levels():
    """Cut-offs and what happened at each level, from the 2021-2026 test predictions.

    Fixed from out-of-sample predictions so a level means the same thing every day.
    """
    if "bigmove_levels" not in _cache:
        p = pd.read_csv(PROCESSED_DIR / "predictions_bigmove.csv")[["prob_" + BIG_MODEL, "target"]]
        prob = p["prob_" + BIG_MODEL]
        low, high = prob.quantile(0.2), prob.quantile(0.8)
        _cache["bigmove_levels"] = {
            "low": float(low), "high": float(high),
            "rate": {
                "calm": float(p.loc[prob <= low, "target"].mean()),
                "normal": float(p.loc[(prob > low) & (prob < high), "target"].mean()),
                "big": float(p.loc[prob >= high, "target"].mean()),
            },
        }
    return _cache["bigmove_levels"]


def move_level(prob, levels):
    """The app's three words for a big-move probability, from the fixed cut-offs."""
    return "big" if prob >= levels["high"] else "calm" if prob <= levels["low"] else "normal"


def bigmove_outlook(ticker):
    from marketplus.bigmove import BIG_MULTIPLE, MODELS as BIG_SETS, build_bigmove_features

    ctx = context()
    if "bigmove_feats" not in ctx:
        day = ctx["next_day"]
        ctx["bigmove_feats"] = build_bigmove_features(
            headlines=ctx["headlines"], prices=ctx["prices"], start=str(day.date()), end=str(day.date())
        )
    f = ctx["bigmove_feats"]
    row = f[f["ticker"] == ticker]
    prob = float(get_bigmove_models()[BIG_MODEL].predict(row[BIG_SETS[BIG_MODEL]])[0])
    lv = bigmove_levels()
    level = move_level(prob, lv)
    typical = float(row["typical_move"].iloc[0])
    return {
        "level": level, "prob": prob, "typical_move": typical, "big_threshold": BIG_MULTIPLE * typical,
        "history_rate": lv["rate"][level], "base_rate": 0.333,
    }
