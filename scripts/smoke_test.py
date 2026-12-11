"""Pre-demo check: call every API endpoint of a running app and check the answers make sense.

Standard library only. Start the app first (python -m marketplus.api), then:
  python scripts/smoke_test.py            # default http://localhost:8000
  python scripts/smoke_test.py --what-if  # also runs FinBERT on a test headline (slower)
It never starts a data refresh.
"""

import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://localhost:8000"
TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "WMT", "XOM", "JPM"]
LEVELS = {"big", "normal", "calm"}


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    start = time.time()
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read()), time.time() - start


def check_overview(d):
    assert [s["ticker"] for s in d["stocks"]] == TICKERS, "all ten stocks, in order"
    for s in d["stocks"]:
        assert 0 < s["prob"] < 1 and s["call"] in {"up", "down"}, s["ticker"]
        assert s["move"]["level"] in LEVELS and s["move"]["big_threshold"] > s["move"]["typical_move"] > 0, s["ticker"]
        assert len(s["spark"]) == 30 and 0.4 < s["history"]["up_rate"] < 0.6, s["ticker"]
    return f"{sum(s['move']['level'] == 'big' for s in d['stocks'])} big-move warnings for {d['stocks'][0]['session']}"


def check_stock(d):
    assert d["prices"] and d["headlines"] is not None and d["reasons"], "prices, headlines, reasons"
    return f"{len(d['prices'])} prices, {len(d['headlines'])} headlines"


def check_status(d):
    assert d.get("refreshed_at") and d.get("next_session"), "a refresh has run"
    warn = d.get("warnings") or []
    return f"refreshed {d['refreshed_at'][:16]}, final={d.get('preopen_final')}, warnings={len(warn)}"


def check_results(d):
    assert set(d["setups"]) == {"close", "preopen"} and d["bigmove"]["overall"]["B"]["roc_auc"] > 0.5
    return f"big-move test AUC (B) {d['bigmove']['overall']['B']['roc_auc']:.4f}"


def check_track(d):
    assert d["rows"] and d["summary"]["all live days"]["n"] == len(d["rows"]), "summary matches rows"
    return f"{len(d['rows'])} scored live calls"


CHECKS = [
    ("/api/status", check_status),
    ("/api/overview", check_overview),
    *[(f"/api/stock/{t}", check_stock) for t in TICKERS],
    ("/api/stocks/NVDA/prediction", lambda d: f"source {d['source']}"),
    ("/api/stocks/NVDA/headlines", lambda d: f"{len(d)} headlines"),
    ("/api/stocks/NVDA/series", lambda d: f"{len(d)} days"),
    ("/api/results", check_results),
    ("/api/track", check_track),
    ("/api/refresh", lambda d: f"refresh running={d['running']}"),
    ("/", None),
]


def main():
    failures = 0
    for path, check in CHECKS:
        try:
            if check is None:  # the built frontend
                with urllib.request.urlopen(BASE + path, timeout=30) as r:
                    page = r.read().decode()
                assert '<div id="root">' in page, "frontend/dist is built and served"
                note, secs = "frontend served", 0.0
            else:
                d, secs = call(path)
                note = check(d)
            print(f"  ok    {path:32} {secs * 1000:6.0f} ms  {note}")
        except (AssertionError, KeyError, TypeError, urllib.error.URLError, json.JSONDecodeError) as error:
            failures += 1
            print(f"  FAIL  {path:32} {type(error).__name__}: {error}")
    if "--what-if" in sys.argv:
        try:
            d, secs = call("/api/predict", {"ticker": "NVDA", "setup": "preopen", "headline": "NVIDIA beats earnings estimates"})
            assert d["what_if"]["label"] in {"positive", "negative", "neutral"}
            print(f"  ok    {'POST /api/predict (what-if)':32} {secs * 1000:6.0f} ms  FinBERT says {d['what_if']['label']}")
        except Exception as error:  # report, don't crash the checklist
            failures += 1
            print(f"  FAIL  POST /api/predict (what-if)  {type(error).__name__}: {error}")
    print("All checks passed." if not failures else f"{failures} check(s) failed.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    if not BASE.startswith("http://localhost"):
        sys.exit("Only for the local app.")
    main()
