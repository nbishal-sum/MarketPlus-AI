"""Tune, run the walk-forward test, and compare Models A, B and C.

Model A: price only. Model B: + the stock's own sentiment.
Model C: + market, sector and macro sentiment and surprise features.
Same algorithm, same search space and budget, same splits for every model.

Two timing setups (see features.py): "close" (original research design) and
"preopen" (decide at 9:00 am, buy at the open, sell at the close).

Writes, per setup, into data/processed/:
  params_<setup>.json, predictions_<setup>.csv, latest_<setup>.csv,
  results_<setup>.json, leak_check_<setup>.json

Run:
  python -m marketplus.evaluate --setup close
  python -m marketplus.evaluate --setup preopen
  python -m marketplus.evaluate --setup preopen --leak-check
"""

import argparse
import json
import random

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from marketplus.config import PROCESSED_DIR, TICKERS
from marketplus.features import build_features, feature_sets, features_file, news_columns

TEST_YEARS = [2021, 2022, 2023, 2024, 2025, 2026]
N_CONFIGS = 30
N_BOOT = 2000
SEED = 42
# Close setup: tuned once on 2020 (the fixed decision in CLAUDE.md).
# Pre-open setup: 2018, 2019 and 2020 each validated on a model trained on the
# years before it, averaged. One unusual year (2020) proved a brittle guide.
TUNING = {"close": [2020], "preopen": [2018, 2019, 2020]}
DEFAULT_PARAMS = {}  # LightGBM's own defaults, the robustness check
COMPARISONS = [("B", "A"), ("C", "A"), ("C", "B")]

SEARCH_SPACE = {
    "num_leaves": [7, 15, 31, 63],
    "learning_rate": [0.01, 0.02, 0.05, 0.1],
    "n_estimators": [100, 200, 400, 800],
    "min_child_samples": [20, 50, 100, 200, 400],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.5, 0.7, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0, 20.0],
}


def sample_configs():
    """The same list of configs is tried for every model, so the budget is identical."""
    rng = random.Random(SEED)
    return [{k: rng.choice(v) for k, v in SEARCH_SPACE.items()} for _ in range(N_CONFIGS)]


def make_model(params):
    extra = {"subsample_freq": 1} if params else {}
    return lgb.LGBMClassifier(**params, **extra, random_state=SEED, n_jobs=-1, verbose=-1, deterministic=True)


def labeled(feats):
    return feats[feats["target"].notna()]


def tune(data, cols, valid_years):
    """Pick hyperparameters using only years up to 2020. Never touches test years."""
    years = data["trading_day"].dt.year
    best, best_auc = None, -1.0
    for params in sample_configs():
        aucs = []
        for vy in valid_years:
            # Train from 2016 up to the validation year, never on it or after it.
            train, valid = data[years < vy], data[years == vy]
            model = make_model(params).fit(train[cols], train["target"])
            aucs.append(roc_auc_score(valid["target"], model.predict_proba(valid[cols])[:, 1]))
        if np.mean(aucs) > best_auc:
            best, best_auc = params, float(np.mean(aucs))
    return best, best_auc


def walk_forward(data, cols, params):
    """For each test year, train on every earlier year and predict that year."""
    years = data["trading_day"].dt.year
    preds, importances = [], []
    for year in TEST_YEARS:
        # Split by date only. Training rows all come before the first test day.
        train, test = data[years < year], data[years == year]
        model = make_model(params).fit(train[cols], train["target"])
        out = test[["ticker", "trading_day", "target", "trade_ret", "no_news"]].copy()
        out["prob"] = model.predict_proba(test[cols])[:, 1]
        out["test_year"] = year
        preds.append(out)
        gain = model.booster_.feature_importance(importance_type="gain")
        importances.append(pd.Series(gain / gain.sum(), index=cols, name=year))
    return pd.concat(preds, ignore_index=True), pd.concat(importances, axis=1).mean(axis=1)


def run_models(data, models, params):
    merged, importance = None, {}
    for name, cols in models.items():
        preds, importance[name] = walk_forward(data, cols, params[name])
        if merged is None:
            merged = preds.drop(columns="prob")
        merged[f"prob_{name}"] = preds["prob"].to_numpy()  # Same rows, same order.
    return merged, importance


def metrics(y, p):
    y = np.asarray(y)
    return {
        "n": int(len(y)),
        "roc_auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(accuracy_score(y, (np.asarray(p) >= 0.5).astype(int))),
        "always_up_accuracy": float(np.mean(y == 1)),
    }


def bootstrap_auc_diff(merged, a, b):
    """AUC(a) - AUC(b) with a 95% interval, resampling whole trading days.

    Stocks move together on the same day, so rows within a day are not
    independent; resampling days keeps each day's rows together.
    """
    rng = np.random.default_rng(SEED)
    day_groups = list(merged.groupby("trading_day").indices.values())
    y = merged["target"].to_numpy()
    pa, pb = merged[f"prob_{a}"].to_numpy(), merged[f"prob_{b}"].to_numpy()
    diffs = []
    for _ in range(N_BOOT):
        picks = rng.integers(0, len(day_groups), len(day_groups))
        idx = np.concatenate([day_groups[i] for i in picks])
        diffs.append(roc_auc_score(y[idx], pa[idx]) - roc_auc_score(y[idx], pb[idx]))
    diffs = np.array(diffs)
    return {
        "diff": float(roc_auc_score(y, pa) - roc_auc_score(y, pb)),
        "low": float(np.percentile(diffs, 2.5)),
        "high": float(np.percentile(diffs, 97.5)),
        "share_above_zero": float((diffs > 0).mean()),
    }


def verdict(ci):
    if ci["low"] <= 0 <= ci["high"]:
        return "interval includes zero: no measurable benefit"
    return "interval above zero: improvement" if ci["low"] > 0 else "interval below zero: worse"


def auc_table(merged, models, by):
    out = {}
    for key, g in merged.groupby(by):
        row = {f"auc_{n}": float(roc_auc_score(g["target"], g[f"prob_{n}"])) for n in models}
        row["n"] = int(len(g))
        if by == "ticker":
            row["news_days"] = float(1 - g["no_news"].mean())
        out[key] = row
    return out


def print_table(title, rows):
    print(f"\n{title}")
    print(pd.DataFrame(rows).T.round(4).to_string())


def run_leak_check(setup, data, models, params):
    """Model C with news shifted one day forward should score clearly higher."""
    shifted = labeled(build_features(setup, news_shift=-1)).dropna(subset=news_columns(setup))
    out = {}
    for name in ["B", "C"]:
        for label, frame in [("correct", data), ("shifted", shifted)]:
            preds, _ = walk_forward(frame, models[name], params[name])
            out[f"{name}_{label}"] = float(roc_auc_score(preds["target"], preds["prob"]))
    print(f"\n[{setup}] Leak check, walk-forward ROC-AUC")
    for name in ["B", "C"]:
        rise = out[f"{name}_shifted"] - out[f"{name}_correct"]
        print(f"  Model {name}: correct {out[f'{name}_correct']:.4f}   shifted {out[f'{name}_shifted']:.4f}   rise {rise:+.4f}")
    return out


def latest_predictions(feats, models, params):
    """Train on every labeled row and predict each stock's final row."""
    train = labeled(feats)
    last = feats.sort_values("trading_day").groupby("ticker").tail(1)
    out = last[["ticker", "trading_day"]].copy()
    for name, cols in models.items():
        model = make_model(params[name]).fit(train[cols], train["target"])
        out[f"prob_{name}"] = model.predict_proba(last[cols])[:, 1]
    return out


def get_params(setup, data, models, retune):
    params_file = PROCESSED_DIR / f"params_{setup}.json"
    tuned = json.loads(params_file.read_text()) if params_file.exists() and not retune else {}
    for name, cols in models.items():
        if name not in tuned:
            best, auc = tune(data, cols, TUNING[setup])
            tuned[name] = {"params": best, "valid_auc": auc, "valid_years": TUNING[setup]}
            print(f"Tuned Model {name} on {TUNING[setup]}: validation ROC-AUC {auc:.4f}, {best}")
    params_file.write_text(json.dumps(tuned, indent=2))
    return tuned, {name: tuned[name]["params"] for name in models}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", choices=["close", "preopen"], default="close")
    parser.add_argument("--leak-check", action="store_true")
    parser.add_argument("--retune", action="store_true", help="ignore saved params")
    args = parser.parse_args()
    setup = args.setup

    feats = pd.read_csv(features_file(setup), parse_dates=["trading_day"])
    data = labeled(feats)
    models = feature_sets(setup)
    tuned, params = get_params(setup, data, models, args.retune)

    if args.leak_check:
        result = run_leak_check(setup, data, models, params)
        (PROCESSED_DIR / f"leak_check_{setup}.json").write_text(json.dumps(result, indent=2))
        return

    merged, importance = run_models(data, models, params)
    merged.to_csv(PROCESSED_DIR / f"predictions_{setup}.csv", index=False)
    y = merged["target"]

    overall = {n: metrics(y, merged[f"prob_{n}"]) for n in models}
    print_table(f"[{setup}] Walk-forward test {TEST_YEARS[0]}-{TEST_YEARS[-1]}, pooled", overall)

    comparisons = {}
    print("\nROC-AUC differences, 95% bootstrap interval over trading days")
    for a, b in COMPARISONS:
        ci = bootstrap_auc_diff(merged, a, b)
        comparisons[f"{a}-{b}"] = ci
        print(f"  {a} - {b}: {ci['diff']:+.4f}  [{ci['low']:+.4f}, {ci['high']:+.4f}]  {verdict(ci)}")

    by_year = auc_table(merged, models, "test_year")
    by_stock = auc_table(merged, models, "ticker")
    by_stock = {t: by_stock[t] for t in TICKERS}
    by_news = {("no news" if k else "with news"): v for k, v in auc_table(merged, models, "no_news").items()}
    print_table("ROC-AUC by test year", by_year)
    print_table("ROC-AUC by stock", by_stock)
    print_table("ROC-AUC, days with news versus without", by_news)

    print("\nModel C feature importance (share of total gain, mean over folds)")
    print(importance["C"].sort_values(ascending=False).round(4).to_string())

    # Robustness: the same comparison with LightGBM's default settings, no tuning.
    robust, _ = run_models(data, models, {n: DEFAULT_PARAMS for n in models})
    robustness = {n: float(roc_auc_score(robust["target"], robust[f"prob_{n}"])) for n in models}
    robustness_cis = {f"{a}-{b}": bootstrap_auc_diff(robust, a, b) for a, b in COMPARISONS}
    print("\nRobustness, LightGBM default settings: ROC-AUC", {k: round(v, 4) for k, v in robustness.items()})
    for k, ci in robustness_cis.items():
        print(f"  {k}: {ci['diff']:+.4f}  [{ci['low']:+.4f}, {ci['high']:+.4f}]  {verdict(ci)}")

    calibration = {}
    for n in models:
        frac_up, mean_pred = calibration_curve(y, merged[f"prob_{n}"], n_bins=10, strategy="quantile")
        calibration[n] = {"mean_predicted": mean_pred.tolist(), "fraction_up": frac_up.tolist()}

    latest = latest_predictions(feats, models, params)
    latest.to_csv(PROCESSED_DIR / f"latest_{setup}.csv", index=False)

    results = {
        "setup": setup,
        "test_years": TEST_YEARS,
        "params": tuned,
        "overall": overall,
        "comparisons": comparisons,
        "by_year": by_year,
        "by_stock": by_stock,
        "by_news": by_news,
        "importance": {n: importance[n].sort_values(ascending=False).to_dict() for n in models},
        "robustness_default_params": {"auc": robustness, "comparisons": robustness_cis},
        "calibration": calibration,
    }
    leak_file = PROCESSED_DIR / f"leak_check_{setup}.json"
    if leak_file.exists():
        results["leak_check"] = json.loads(leak_file.read_text())
    (PROCESSED_DIR / f"results_{setup}.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved results_{setup}.json, predictions_{setup}.csv, latest_{setup}.csv")


if __name__ == "__main__":
    main()
