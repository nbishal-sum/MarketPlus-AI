"""Big-move model: will today's move be unusually large, up or down?

Decided at 9:00 am on day t (the pre-open setup). Target: 1 if the move from
the close of t-1 to the close of t, in either direction, is more than 1.5 times
the stock's typical move. Typical = median absolute daily return over the
previous 60 sessions. All choices here were fixed before any result was seen.

Models (same algorithm, search space, budget and splits):
  A: pre-open price features + volatility features
  B: A + the stock's own news + earnings-headline count
  C: B + market, sector and macro news

Writes data/processed/features_bigmove.csv, params_bigmove.json,
predictions_bigmove.csv, results_bigmove.json, leak_check_bigmove.json.

Run:
  python -m marketplus.bigmove --leak-check
  python -m marketplus.bigmove
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from marketplus.align import load_prices
from marketplus.config import PROCESSED_DIR, STUDY_END, STUDY_START, TICKERS
from marketplus.evaluate import (
    COMPARISONS, TEST_YEARS, bootstrap_auc_diff, labeled, metrics, print_table, run_models, tune, verdict,
)
from marketplus.features import (
    CONTEXT_FEATURES, OVERNIGHT_FEATURES, PRICE_FEATURES, SENTIMENT_FEATURES, assign_preopen_days,
    build_features, load_scored_headlines, load_study_prices,
)

BIG_MULTIPLE = 1.5
TYPICAL_WINDOW = 60
VOL_FEATURES = ["abs_ret_1", "vol_5", "range_1", "vol_ratio", "typical_move"]
EARNINGS_FEATURES = ["earnings_count", "abs_sent_mean"]
EARNINGS_PATTERN = (
    r"\b(earnings|eps|revenue|guidance|quarterly results|beats|misses|"
    r"(first|second|third|fourth)[- ]quarter|q[1-4] (results|earnings|sales))\b"
)
MODELS = {
    "A": PRICE_FEATURES + VOL_FEATURES,
    "B": PRICE_FEATURES + VOL_FEATURES + SENTIMENT_FEATURES + OVERNIGHT_FEATURES + EARNINGS_FEATURES,
    "C": PRICE_FEATURES + VOL_FEATURES + SENTIMENT_FEATURES + OVERNIGHT_FEATURES + EARNINGS_FEATURES + CONTEXT_FEATURES,
}
NEWS_COLS = SENTIMENT_FEATURES + OVERNIGHT_FEATURES + EARNINGS_FEATURES + CONTEXT_FEATURES
TUNE_YEARS = [2018, 2019, 2020]
ALERT_SHARE = 0.20  # "strongest warnings" = top 20% of days by predicted probability


def volatility_frame(stocks):
    """Target and volatility features per stock, as known at 9:00 am on day t."""
    rows = []
    for _, p in stocks.groupby("ticker"):
        p = p.sort_values("trading_day").copy()
        ret = p["adj_close"].pct_change(fill_method=None)
        move = ret.abs()
        # Typical move uses sessions before t only (shift 1), so the bar for
        # "big" is known before the day starts.
        typical = move.shift(1).rolling(TYPICAL_WINDOW, min_periods=40).median()
        p["typical_move"] = typical
        p["move"] = move
        p["target_big"] = np.where(move.notna() & typical.notna(), (move > BIG_MULTIPLE * typical).astype(float), np.nan)
        # Everything below describes day t-1 or earlier: shift(1) within the ticker.
        p["abs_ret_1"] = move.shift(1)
        p["vol_5"] = ret.rolling(5).std().shift(1)
        vol_20 = ret.rolling(20).std().shift(1)
        p["vol_ratio"] = p["vol_5"] / vol_20
        p["range_1"] = ((p["high"] - p["low"]) / p["close"]).shift(1)
        rows.append(p[["ticker", "trading_day", "move", "target_big"] + VOL_FEATURES])
    return pd.concat(rows, ignore_index=True)


def earnings_frame(h, end):
    """Earnings-related headline count and absolute tone, per pre-open window."""
    h = assign_preopen_days(h, end)
    h = h.assign(is_earn=h["headline"].fillna("").str.lower().str.contains(EARNINGS_PATTERN, regex=True))
    return h.groupby(["ticker", "trading_day"]).agg(
        earnings_count=("is_earn", "sum"), abs_sent_mean=("score", lambda s: s.abs().mean())
    ).reset_index()


def build_bigmove_features(news_shift=0, headlines=None, prices=None, start=STUDY_START, end=STUDY_END):
    h = load_scored_headlines() if headlines is None else headlines
    prices = load_study_prices() if prices is None else prices
    base = build_features("preopen", news_shift=news_shift, headlines=h, prices=prices, start=start, end=end)
    base = base.drop(columns=["target", "trade_ret"])
    vol = volatility_frame(prices[0])
    earn = earnings_frame(h, end)
    f = base.merge(vol, on=["ticker", "trading_day"], how="left").merge(earn, on=["ticker", "trading_day"], how="left")
    f[EARNINGS_FEATURES] = f[EARNINGS_FEATURES].fillna(0)
    if news_shift:
        # Leak check: the earnings columns move with the other news columns.
        f[EARNINGS_FEATURES] = f.sort_values(["ticker", "trading_day"]).groupby("ticker")[EARNINGS_FEATURES].shift(news_shift)
    f["target"] = f["target_big"]
    f["trade_ret"] = f["move"]  # carried along for reports; no trading here
    return f.drop(columns=["target_big"])


def alert_stats(merged, model):
    """Big-move rate on the model's top 20% days, per test year, against the base rate."""
    out = {}
    for year, g in merged.groupby("test_year"):
        cut = g[f"prob_{model}"].quantile(1 - ALERT_SHARE)
        alerts = g[g[f"prob_{model}"] >= cut]
        out[int(year)] = {"base_rate": float(g["target"].mean()), "alert_rate": float(alerts["target"].mean())}
    # Pooled over years, each year's top 20% chosen within that year.
    flat = {
        "base_rate": float(merged["target"].mean()),
        "alert_rate": float(np.mean([v["alert_rate"] for v in out.values()])),
    }
    return {"by_year": out, "overall": flat}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--leak-check", action="store_true")
    args = parser.parse_args()

    feats_file = PROCESSED_DIR / "features_bigmove.csv"
    if not feats_file.exists():
        build_bigmove_features().to_csv(feats_file, index=False)
    feats = pd.read_csv(feats_file, parse_dates=["trading_day"])
    data = labeled(feats).dropna(subset=VOL_FEATURES)
    print(f"Rows {len(data)}, share of big-move days {data['target'].mean():.3f}")

    params_file = PROCESSED_DIR / "params_bigmove.json"
    if params_file.exists():
        tuned = json.loads(params_file.read_text())
    else:
        tuned = {}
        for name, cols in MODELS.items():
            best, auc = tune(data, cols, TUNE_YEARS)
            tuned[name] = {"params": best, "valid_auc": auc, "valid_years": TUNE_YEARS}
            print(f"Tuned Model {name}: validation ROC-AUC {auc:.4f}, {best}")
        params_file.write_text(json.dumps(tuned, indent=2))
    params = {n: tuned[n]["params"] for n in MODELS}

    if args.leak_check:
        shifted = labeled(build_bigmove_features(news_shift=-1)).dropna(subset=VOL_FEATURES + NEWS_COLS)
        out = {}
        for label, frame in [("correct", data), ("shifted", shifted)]:
            merged, _ = run_models(frame, {k: MODELS[k] for k in ["B", "C"]}, {k: params[k] for k in ["B", "C"]})
            for k in ["B", "C"]:
                out[f"{k}_{label}"] = float(roc_auc_score(merged["target"], merged[f"prob_{k}"]))
        print("\n[bigmove] Leak check, walk-forward ROC-AUC")
        for k in ["B", "C"]:
            print(f"  Model {k}: correct {out[f'{k}_correct']:.4f}   shifted {out[f'{k}_shifted']:.4f}")
        (PROCESSED_DIR / "leak_check_bigmove.json").write_text(json.dumps(out, indent=2))
        return

    merged, importance = run_models(data, MODELS, params)
    merged.to_csv(PROCESSED_DIR / "predictions_bigmove.csv", index=False)
    y = merged["target"]
    overall = {n: metrics(y, merged[f"prob_{n}"]) for n in MODELS}
    for n in MODELS:
        overall[n]["always_no_accuracy"] = float(np.mean(y == 0))
    print_table(f"[bigmove] Walk-forward test {TEST_YEARS[0]}-{TEST_YEARS[-1]}", overall)

    comparisons = {}
    print("\nROC-AUC differences, 95% bootstrap interval over trading days")
    for a, b in COMPARISONS:
        ci = bootstrap_auc_diff(merged, a, b)
        comparisons[f"{a}-{b}"] = ci
        print(f"  {a} - {b}: {ci['diff']:+.4f}  [{ci['low']:+.4f}, {ci['high']:+.4f}]  {verdict(ci)}")

    alerts = {n: alert_stats(merged, n) for n in MODELS}
    print(f"\nBig-move rate on each model's top {ALERT_SHARE:.0%} warning days (base rate {y.mean():.3f})")
    for n in MODELS:
        print(f"  Model {n}: {alerts[n]['overall']['alert_rate']:.3f}")

    by_stock = {}
    for t, g in merged.groupby("ticker"):
        by_stock[t] = {f"auc_{n}": float(roc_auc_score(g["target"], g[f"prob_{n}"])) for n in MODELS} | {"base_rate": float(g["target"].mean())}
    print_table("ROC-AUC by stock", {t: by_stock[t] for t in TICKERS})
    print("\nModel C importance (top 12)")
    print(importance["C"].sort_values(ascending=False).head(12).round(4).to_string())

    results = {
        "definition": f"|close(t)/close(t-1) - 1| > {BIG_MULTIPLE} x median |daily return| over previous {TYPICAL_WINDOW} sessions; decided 9:00 am",
        "params": tuned, "overall": overall, "comparisons": comparisons, "alerts": alerts, "by_stock": by_stock,
        "importance": {n: importance[n].sort_values(ascending=False).to_dict() for n in MODELS},
    }
    leak = PROCESSED_DIR / "leak_check_bigmove.json"
    if leak.exists():
        results["leak_check"] = json.loads(leak.read_text())
    (PROCESSED_DIR / "results_bigmove.json").write_text(json.dumps(results, indent=2))
    print("\nSaved results_bigmove.json")


if __name__ == "__main__":
    main()
