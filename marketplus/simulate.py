"""Trading simulation (stretch goal 1). Kept separate from the ML evaluation.

Uses only the walk-forward TEST predictions (2021-2026), so every trade is made
by a model that never saw that year.

Pre-open strategy (practical): at 9:00 am, buy every stock whose predicted
probability of closing above its open is above the threshold, in equal weights,
at the open; sell at the close. Cash on days with no signal.

Close strategy (idealized): at the close of t, hold until the close of t+1 the
stocks with probability above the threshold. It assumes buying at the very close
price the model just used, which a real trader cannot quite do.

Two picking rules: probability above 0.5, or the top 3 stocks each day.

Benchmarks: buy-and-hold the ten stocks in equal weights, and (pre-open only)
buying all ten at every open and selling at every close.

Costs are charged per side as a fraction of the traded amount (1 bp = 0.01%).

Run: python -m marketplus.simulate
"""

import json

import numpy as np
import pandas as pd

from marketplus.config import PROCESSED_DIR

COSTS_BPS = [0, 2, 5]  # per side
THRESHOLD = 0.5
TOP_K = 3
RULES = ["threshold", "top3"]
TRADING_DAYS = 252


def stats(daily):
    daily = daily.fillna(0)
    equity = (1 + daily).cumprod()
    years = len(daily) / TRADING_DAYS
    vol = daily.std() * np.sqrt(TRADING_DAYS)
    return {
        "total_return": float(equity.iloc[-1] - 1),
        "annual_return": float(equity.iloc[-1] ** (1 / years) - 1),
        "annual_vol": float(vol),
        "sharpe": float(daily.mean() * TRADING_DAYS / vol) if vol > 0 else 0.0,
        "max_drawdown": float((equity / equity.cummax() - 1).min()),
    }


def pick(preds, prob_col, rule):
    """Rows the strategy holds. rule is "threshold" or "top3"."""
    if rule == "threshold":
        return preds[preds[prob_col] > THRESHOLD]
    # The three stocks with the highest probability that day. k=3 was fixed in
    # advance, not tuned; it tests the ranking, which is what ROC-AUC measures.
    return preds.sort_values(prob_col, ascending=False).groupby("trading_day").head(TOP_K)


def strategy_returns(preds, prob_col, cost, intraday, rule):
    """Equal-weight return of the picked stocks each day, after costs."""
    picks = pick(preds, prob_col, rule)
    days = pd.Index(sorted(preds["trading_day"].unique()))
    gross = picks.groupby("trading_day")["trade_ret"].mean().reindex(days)
    invested = gross.notna()  # NaN = in cash that day
    if intraday:
        # Bought at the open and sold at the close every day: both sides, every day.
        costs = invested * 2 * cost
    else:
        # Held from close to close: pay only for weights that change (turnover).
        weights = picks.assign(w=1 / picks.groupby("trading_day")["ticker"].transform("size"))
        weights = weights.pivot(index="trading_day", columns="ticker", values="w").reindex(days).fillna(0)
        costs = weights.diff().abs().sum(axis=1).fillna(weights.iloc[0].sum()) * cost
    net = gross.fillna(0) - costs
    return net, float(invested.mean()), int(len(picks)), float((picks["trade_ret"] > 0).mean())


def buy_and_hold(prices):
    """Equal weight across the ten stocks, rebalanced daily, from adjusted closes."""
    wide = prices.pivot(index="trading_day", columns="ticker", values="adj_close").sort_index()
    return wide.pct_change().mean(axis=1)


def excess_vs(net, benchmark):
    """Annual excess return over the benchmark, with a 95% bootstrap interval over days."""
    excess = (net - benchmark.fillna(0)).to_numpy()
    rng = np.random.default_rng(0)
    boots = [rng.choice(excess, len(excess)).mean() * TRADING_DAYS for _ in range(2000)]
    return {
        "excess_annual": float(excess.mean() * TRADING_DAYS),
        "excess_low": float(np.percentile(boots, 2.5)),
        "excess_high": float(np.percentile(boots, 97.5)),
    }


def main():
    out, curves = {}, {}
    prices = pd.read_csv(PROCESSED_DIR / "features_preopen.csv", usecols=["ticker", "trading_day", "adj_close"],
                         parse_dates=["trading_day"])

    for setup in ["preopen", "close"]:
        preds = pd.read_csv(PROCESSED_DIR / f"predictions_{setup}.csv", parse_dates=["trading_day"])
        days = pd.Index(sorted(preds["trading_day"].unique()))
        bh = buy_and_hold(prices)
        if setup == "close":
            # A close-setup trade on day t earns the move from t to t+1, so line
            # buy-and-hold up with that same day.
            bh = bh.shift(-1)
        bh = bh.reindex(days).fillna(0)
        rows = {"buy_and_hold": stats(bh) | {"days_invested": 1.0}}
        curves[f"{setup}:buy_and_hold"] = (1 + bh.fillna(0)).cumprod()

        if setup == "preopen":
            for bps in COSTS_BPS:
                every = preds.groupby("trading_day")["trade_ret"].mean().reindex(days) - 2 * bps / 1e4
                rows[f"all_intraday_{bps}bp"] = stats(every) | {"days_invested": 1.0}

        for rule in RULES:
            for model in ["A", "B", "C"]:
                for bps in COSTS_BPS:
                    net, invested, trades, hits = strategy_returns(
                        preds, f"prob_{model}", bps / 1e4, setup == "preopen", rule
                    )
                    rows[f"{rule}_{model}_{bps}bp"] = stats(net) | {
                        "days_invested": invested, "trades": trades, "hit_rate": hits
                    } | excess_vs(net, bh)
                    if bps == 2:
                        curves[f"{setup}:{rule}_{model}_2bp"] = (1 + net).cumprod()
        out[setup] = rows

        table = pd.DataFrame(rows).T
        print(f"\n[{setup}] Test period {days.min().date()} to {days.max().date()}, threshold {THRESHOLD}")
        print(table[["total_return", "annual_return", "annual_vol", "sharpe", "max_drawdown", "days_invested", "hit_rate",
                     "excess_annual", "excess_low", "excess_high"]]
              .round(3).to_string())

    (PROCESSED_DIR / "simulation.json").write_text(json.dumps(out, indent=2))
    curve_frame = pd.DataFrame(curves)
    curve_frame.index.name = "trading_day"
    curve_frame.to_csv(PROCESSED_DIR / "equity_curves.csv")
    print("\nSaved simulation.json and equity_curves.csv")


if __name__ == "__main__":
    main()
