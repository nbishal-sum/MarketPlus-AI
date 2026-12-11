# MarketPlus AI

Does financial-news sentiment improve next-day stock prediction compared with using
historical price information alone?

The project is one controlled comparison: the same LightGBM model trained with and
without news-sentiment features, on ten large US stocks (AAPL, MSFT, GOOGL, AMZN,
TSLA, NVDA, META, WMT, XOM, JPM) from 2016 to September 2026. Headlines are scored
with FinBERT (`ProsusAI/finbert`, used as is). A small web app shows the forecasts.

## Results in one minute

All scores are ROC-AUC on a walk-forward test over 2021-2026 (0.50 = no skill).
The interval is a 95% bootstrap over whole trading days.

| Question | Best model | News effect (95% interval) |
| --- | --- | --- |
| Will it close above its open? (forecast at 9:00 am) | 0.5133 | C − A +0.0044 [−0.0066, +0.0163] |
| Will tomorrow close higher? (forecast at the close) | 0.4956 | B − A +0.0019 [−0.0035, +0.0072] |
| Will it move more than 1.5× its normal daily swing? | 0.6102 | C − A +0.0047 [−0.0013, +0.0108] |

- **Model A:** price features only.
- **Model B:** A plus sentiment of news about the stock.
- **Model C:** B plus market, sector and economy news sentiment.

Direction is close to guessing with or without news. Move size is predictable, mostly
from recent volatility. Every news effect interval includes zero, so sentiment showed
no measurable benefit.

## Leakage safeguards

- Each forecast uses only information published before its decision time (9:00 am or
  the 4:00 pm close), using the article's `created_at` time converted to New York time.
- Trading days, early closes and holidays come from an exchange calendar, not hard-coded hours.
- Testing is walk-forward by year. Tuning was done once on 2016-2020 and then fixed.
- A leak check shifts news one day forward. The score rises sharply under the shift
  and falls back under correct alignment.

## The app

A React frontend with a small FastAPI backend. There is no database: the backend reads
the CSV and JSON files the pipeline writes to `data/` and keeps them in memory.

- **Today:** the outlook for the next trading day.
  - Every stock gets a big-move chance (Big move likely / Normal day / Calm day likely).
    A big move is a day whose close-to-close change is more than 1.5× the stock's
    normal swing, which happens on about 1 day in 3.
  - Every stock gets an up/down chance: will it close above its opening price?
  - A price chart shows a forecast cone and the daily news mood.
  - Each forecast's main reasons are in plain words, and the latest headlines carry
    their FinBERT mood.
- **Track record:** every big-move call made after the study period, next to what happened.
- **Research** (footer link): the full model comparison, confidence intervals and leak checks.
- **Live prices** come from Alpaca's IEX feed. They are display only and never used by the models.
- **Get latest data** downloads new prices and news, scores them and re-runs the saved models.
- The app has a light and a dark theme.

## Setup

Requires Python 3.13 and Node.js.

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
scripts/fix_lightgbm_macos.sh        # macOS only: points LightGBM at a bundled libomp
cp .env.example .env                 # then add your Alpaca API keys; never commit .env
```

## Data

`data/` is not in the repository. It holds about 270 MB of downloaded prices, news,
scores and trained models. The news is licensed content and is not redistributed here.

The pipeline rebuilds it from the project root. Each step reads the previous step's files:

```
python -m marketplus.prices          # daily prices for 10 stocks + SPY (Yahoo Finance)
python -m marketplus.news            # Alpaca news, resumable, one file per stock per year
python -m marketplus.align           # assign each headline to a trading day
python -m marketplus.handcheck       # headlines near the cutoffs, for a manual check
python -m marketplus.sentiment       # FinBERT score per unique headline, cached
python -m marketplus.features        # feature tables
python -m marketplus.evaluate --setup preopen --leak-check
python -m marketplus.evaluate --setup preopen                # 9:00 am setup: A vs B vs C
python -m marketplus.evaluate --setup close --leak-check
python -m marketplus.evaluate --setup close                  # close setup
python -m marketplus.bigmove --leak-check && python -m marketplus.bigmove   # big-move model
python -m marketplus.simulate        # trading simulation with costs vs buy-and-hold
python -m marketplus.refresh         # bring data to today: live forecasts + track record
```

Note: Alpaca's news API now serves only articles from 29 April 2026 onward, from a
different provider, so a fresh download cannot reproduce the original news history.

## Run the app

```
cd frontend && npm install && npm run build && cd ..
python -m marketplus.api             # open http://localhost:8000
```

For frontend development, run the API, then `cd frontend && npm run dev`.
Vite forwards `/api` requests to port 8000.

## Tests

```
python -m unittest discover -s tests  # 45 tests: leakage, day assignment, live record, refresh, live prices
python scripts/smoke_test.py          # checks every API endpoint (the app must be running)
```

## Project layout

```
marketplus/   pipeline, models and the FastAPI service (api.py)
frontend/      React app (Vite, Framer Motion)
tests/         unit tests
scripts/       setup and smoke-test helpers
```
