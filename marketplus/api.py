"""Small FastAPI service that serves stored headlines, sentiment and predictions.

It only reads files written by the pipeline; it never trains or scores.
Study results come from data/processed; live data (after `python -m
marketplus.refresh`) from data/live. If frontend/dist exists, it also serves
the React app.

Run: python -m marketplus.api   then open http://localhost:8000
"""

import contextlib
import io
import json
import threading
import traceback

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from marketplus import predict as engine

from marketplus.config import DATA_DIR, PROCESSED_DIR, ROOT, TICKERS

app = FastAPI(title="MarketPlus AI")
LIVE_DIR = DATA_DIR / "live"
SETUPS = ["preopen", "close"]


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def with_label(h):
    probs = h[["p_pos", "p_neg", "p_neu"]].to_numpy()
    h["label"] = pd.Series(["positive", "negative", "neutral"]).iloc[probs.argmax(axis=1)].to_numpy()
    return h


def load_headlines():
    cols = ["ticker", "id", "headline", "available_at", "trading_day"]
    h = pd.read_csv(PROCESSED_DIR / "headlines.csv", usecols=cols)
    if (LIVE_DIR / "headlines_live.csv").exists():
        h = pd.concat([h, pd.read_csv(LIVE_DIR / "headlines_live.csv", usecols=cols)], ignore_index=True)
    h = h.drop_duplicates(["ticker", "id"])
    scores = pd.read_csv(PROCESSED_DIR / "sentiment_scores.csv").drop_duplicates("id")
    h = with_label(h.merge(scores, on="id", how="inner"))
    h["_t"] = pd.to_datetime(h["available_at"], utc=True)
    return h.sort_values("_t", ascending=False).drop(columns="_t")


def load_series():
    """Daily price and sentiment per stock (close setup days), study plus live."""
    cols = ["ticker", "trading_day", "adj_close", "sent_mean", "headline_count"]
    study = pd.read_csv(PROCESSED_DIR / "features_close.csv", usecols=cols)
    preds = pd.read_csv(PROCESSED_DIR / "predictions_preopen.csv",
                        usecols=["ticker", "trading_day", "target", "prob_A", "prob_B", "prob_C"])
    frames = [study]
    live_file = LIVE_DIR / "predictions_live.csv"
    if live_file.exists():
        live = pd.read_csv(live_file)
        frames.append(live[live["setup"] == "close"][cols])
        lp = live[(live["setup"] == "preopen") & live["target"].notna()]
        preds = pd.concat([preds, lp[preds.columns]], ignore_index=True)
    s = pd.concat(frames, ignore_index=True).drop_duplicates(["ticker", "trading_day"], keep="last")
    # Pre-open probabilities are for the same calendar day's open-to-close move.
    return s.merge(preds, on=["ticker", "trading_day"], how="left").sort_values(["ticker", "trading_day"])


STATE = {}


def load_all():
    """(Re)load every file the app reads. Called at startup and after a refresh."""
    STATE["headlines"] = load_headlines()
    STATE["series"] = load_series()
    STATE["results"] = {s: read_json(PROCESSED_DIR / f"results_{s}.json") for s in SETUPS}
    STATE["simulation"] = read_json(PROCESSED_DIR / "simulation.json")
    STATE["bigmove"] = read_json(PROCESSED_DIR / "results_bigmove.json")
    curves = PROCESSED_DIR / "equity_curves.csv"
    STATE["curves"] = pd.read_csv(curves) if curves.exists() else None
    STATE["status"] = read_json(LIVE_DIR / "status.json")
    live = LIVE_DIR / "predictions_live.csv"
    STATE["live"] = pd.read_csv(live) if live.exists() else None
    big_live = LIVE_DIR / "bigmove_live.csv"
    STATE["bigmove_live"] = pd.read_csv(big_live) if big_live.exists() else None
    STATE["overview"] = None  # rebuilt on first request
    engine.clear_cache()


load_all()


def price_summary(ticker):
    s = STATE["series"][STATE["series"]["ticker"] == ticker]
    last, prev = s["adj_close"].iloc[-1], s["adj_close"].iloc[-2]
    return {"price": float(last), "change": float(last / prev - 1), "price_date": str(s["trading_day"].iloc[-1])[:10],
            "spark": [round(float(v), 2) for v in s["adj_close"].tail(30)]}


def overview_rows():
    if STATE["overview"] is None:
        STATE["overview"] = [engine.simple_call(t) | price_summary(t) for t in TICKERS]
    return STATE["overview"]


def check_ticker(ticker):
    ticker = ticker.upper()
    if ticker not in TICKERS:
        raise HTTPException(404, f"Unknown stock {ticker}")
    return ticker


def next_predictions():
    """Live next-session predictions if a refresh has run, else the study's last day."""
    if STATE["live"] is not None:
        nxt = STATE["live"][STATE["live"]["target"].isna()]
        source = "live"
    else:
        frames = []
        for s in SETUPS:
            f = pd.read_csv(PROCESSED_DIR / f"latest_{s}.csv")
            f["setup"] = s
            frames.append(f)
        nxt = pd.concat(frames)
        source = "study"
    return nxt, source


@app.get("/api/overview")
def overview():
    """Home page: one plain Up/Down call per stock."""
    try:
        return {"stocks": overview_rows(), "status": STATE["status"]}
    except RuntimeError as error:
        raise HTTPException(400, str(error))


@app.get("/api/stock/{ticker}")
def stock(ticker: str, days: int = 130):
    ticker = check_ticker(ticker)
    row = next(r for r in overview_rows() if r["ticker"] == ticker)
    s = STATE["series"][STATE["series"]["ticker"] == ticker].tail(min(days, 3000))
    prices = [{"date": str(d)[:10], "price": float(p)} for d, p in zip(s["trading_day"], s["adj_close"])]
    news = STATE["headlines"][STATE["headlines"]["ticker"] == ticker].head(15)
    headlines = [{"headline": r.headline, "time": str(r.available_at)[:16], "label": r.label} for r in news.itertuples()]
    return row | {"prices": prices, "headlines": headlines, "move_history": move_history(ticker)}


def move_rows(frame):
    return [{"ticker": r.ticker, "date": str(r.trading_day)[:10], "level": r.level, "move": float(r.move),
             "big_threshold": float(r.big_threshold), "was_big": bool(r.target)} for r in frame.itertuples()]


def move_history(ticker, n=10):
    """The app's past big-move calls for one stock, next to what happened."""
    b = STATE["bigmove_live"]
    if b is None:
        return None
    done = b[(b["ticker"] == ticker) & b["target"].notna()].sort_values("trading_day")
    warned = done[done["level"] == "big"]
    return {
        "recent": move_rows(done.tail(n).iloc[::-1]),
        "warnings": int(len(warned)), "warnings_big": int(warned["target"].sum()),
        "days": int(len(done)), "since": str(done["trading_day"].min())[:10] if len(done) else None,
    }


@app.get("/api/status")
def status():
    return STATE["status"] or {"refreshed_at": None}


@app.get("/api/quotes")
def quotes():
    """Live prices for display. Never used as model input (that would leak the close)."""
    from marketplus.quotes import get_quotes

    try:
        return get_quotes()
    except RuntimeError as error:
        raise HTTPException(503, f"Live prices unavailable: {error}")


@app.get("/api/stocks/{ticker}/prediction")
def prediction(ticker: str):
    ticker = check_ticker(ticker)
    nxt, source = next_predictions()
    out = {"ticker": ticker, "source": source}
    for _, r in nxt[nxt["ticker"] == ticker].iterrows():
        out[r["setup"]] = {
            "trading_day": str(r["trading_day"])[:10],
            "prob_A": float(r["prob_A"]), "prob_B": float(r["prob_B"]), "prob_C": float(r["prob_C"]),
        }
    return out


@app.get("/api/stocks/{ticker}/headlines")
def headlines(ticker: str, limit: int = 40):
    ticker = check_ticker(ticker)
    rows = STATE["headlines"][STATE["headlines"]["ticker"] == ticker].head(min(limit, 200))
    return rows[["id", "headline", "available_at", "trading_day", "score", "label"]].to_dict(orient="records")


@app.get("/api/stocks/{ticker}/series")
def series(ticker: str, days: int = 180):
    ticker = check_ticker(ticker)
    out = STATE["series"][STATE["series"]["ticker"] == ticker].tail(min(days, 3000)).drop(columns="ticker")
    return json.loads(out.to_json(orient="records"))  # NaN becomes null


@app.get("/api/results")
def results():
    curves = None
    if STATE["curves"] is not None:
        # One point per week keeps the payload small for the chart.
        curves = json.loads(STATE["curves"].iloc[::5].to_json(orient="records"))
    return {"setups": STATE["results"], "simulation": STATE["simulation"], "curves": curves, "live": STATE["status"], "bigmove": STATE["bigmove"],
            "bigmove_recent": recent_warnings()}


@app.get("/api/track")
def track():
    """Every live big-move call with its outcome, plus the summary from the refresh."""
    b = STATE["bigmove_live"]
    if b is None:
        return {"summary": None, "rows": []}
    done = b[b["target"].notna()].sort_values(["trading_day", "ticker"], ascending=[False, True])
    return {"summary": (STATE["status"] or {}).get("bigmove_track"), "source_change": (STATE["status"] or {}).get("source_change"),
            "rows": move_rows(done)}


def recent_warnings(n=15):
    """Latest "big move likely" calls across all stocks, with what happened."""
    b = STATE["bigmove_live"]
    if b is None:
        return None
    done = b[(b["level"] == "big") & b["target"].notna()].sort_values(["trading_day", "ticker"])
    return move_rows(done.tail(n).iloc[::-1])


# ---------------------------------------------------------------- interactive

class PredictRequest(BaseModel):
    ticker: str
    setup: str = "preopen"
    headline: str | None = None


class ScoreRequest(BaseModel):
    headline: str


JOB = {"running": False, "started_at": None, "finished_at": None, "error": None, "log": ""}
JOB_LOCK = threading.Lock()


def run_refresh():
    """Run the same refresh as the command line, in a background thread."""
    from marketplus import refresh

    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            refresh.main()
        load_all()
    except BaseException:  # SystemExit from the news download included
        JOB["error"] = traceback.format_exc(limit=2).splitlines()[-1]
    finally:
        JOB["log"] = buffer.getvalue()[-3000:]
        JOB["finished_at"] = pd.Timestamp.now(tz="America/New_York").isoformat()
        JOB["running"] = False


@app.post("/api/refresh")
def start_refresh():
    with JOB_LOCK:
        if not JOB["running"]:
            JOB.update(running=True, error=None, log="", finished_at=None,
                       started_at=pd.Timestamp.now(tz="America/New_York").isoformat())
            threading.Thread(target=run_refresh, daemon=True).start()
    return JOB


@app.get("/api/refresh")
def refresh_status():
    return JOB


@app.post("/api/predict")
def predict(req: PredictRequest):
    if JOB["running"]:
        raise HTTPException(409, "Data is being refreshed; try again in a moment.")
    headline = (req.headline or "").strip()[:300] or None
    try:
        return engine.predict(req.ticker, req.setup, headline)
    except (ValueError, RuntimeError) as error:
        raise HTTPException(400, str(error))


@app.post("/api/score")
def score(req: ScoreRequest):
    text = req.headline.strip()[:300]
    if not text:
        raise HTTPException(400, "Empty headline")
    return engine.score_text(text)


DIST = ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
