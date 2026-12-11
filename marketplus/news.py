"""Download Alpaca news into data/raw/news/, one JSON Lines file per stock per year.

A finished file is never downloaded again, so an interrupted run resumes by
running the same command.

Run: python -m marketplus.news --check
     python -m marketplus.news --tickers AAPL --years 2023
     python -m marketplus.news
"""

import argparse
import json
import os
import time

import pandas as pd
import requests

from marketplus.config import (
    ENV_FILE,
    NEWS_END,
    NEWS_START,
    NEWS_SYMBOLS,
    RAW_NEWS_DIR,
    TICKERS,
)

NEWS_URL = "https://data.alpaca.markets/v1beta1/news"
PAGE_SIZE = 50  # The API maximum.
SECONDS_BETWEEN_REQUESTS = 0.32  # About 187 a minute, under the Basic plan's 200.
MAX_ATTEMPTS = 6


def load_keys():
    """Read the two Alpaca keys from .env. They are never printed."""
    keys = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                name, value = line.split("=", 1)
                keys[name.strip()] = value.strip().strip("\"'")
    api_key = keys.get("ALPACA_API_KEY") or os.environ.get("ALPACA_API_KEY")
    secret_key = keys.get("ALPACA_SECRET_KEY") or os.environ.get("ALPACA_SECRET_KEY")
    if not api_key or not secret_key:
        raise SystemExit("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set in .env")
    return {"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": secret_key}


def get_page(session, headers, params):
    """Fetch one page, waiting and retrying on rate limits and server errors."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = session.get(NEWS_URL, headers=headers, params=params, timeout=30)
        except requests.RequestException as error:
            # Dropped connections happen on long runs. Print the type only,
            # because the full message can include the request details.
            print(f"  {type(error).__name__}, waiting {2**attempt}s")
            time.sleep(2**attempt)
            continue
        if response.status_code == 200:
            return response.json(), response.headers
        if response.status_code == 429 or response.status_code >= 500:
            wait = 2**attempt
            reset = response.headers.get("X-RateLimit-Reset")
            if response.status_code == 429 and reset:
                wait = max(wait, int(reset) - time.time() + 1)
            print(f"  HTTP {response.status_code}, waiting {wait:.0f}s")
            time.sleep(wait)
            continue
        raise SystemExit(f"HTTP {response.status_code}: {response.text[:300]}")
    raise SystemExit(f"Gave up after {MAX_ATTEMPTS} attempts")


def year_range(year):
    """Return the start and end of one file's window.

    The API filters on updated_at, so a file holds the articles last updated in
    that year, whatever year they were written. Only the merged files are complete.
    """
    first = pd.Timestamp(NEWS_START)
    last = pd.Timestamp(NEWS_END)
    start = max(first, pd.Timestamp(year=year, month=1, day=1))
    end = min(last, pd.Timestamp(year=year, month=12, day=31))
    # Full timestamps, because a bare end date might be read as that day's midnight.
    return start.strftime("%Y-%m-%dT00:00:00Z"), end.strftime("%Y-%m-%dT23:59:59Z")


def download_year(session, headers, ticker, year):
    """Fetch every page for one stock-year. Returns the articles and request count."""
    start, end = year_range(year)
    params = {
        "symbols": NEWS_SYMBOLS[ticker],
        "start": start,
        "end": end,
        "limit": PAGE_SIZE,
        "sort": "asc",
        "include_content": "false",  # Only headlines are scored.
    }
    articles = []
    requests_made = 0
    while True:
        body, _ = get_page(session, headers, params)
        requests_made += 1
        articles.extend(body.get("news") or [])
        token = body.get("next_page_token")
        if not token:
            return articles, requests_made
        params["page_token"] = token
        time.sleep(SECONDS_BETWEEN_REQUESTS)


def save_year(path, articles):
    # Write to a temporary name first, so an interrupted run never leaves a
    # partial file that would later look finished.
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as handle:
        for article in articles:
            handle.write(json.dumps(article) + "\n")
    temporary.replace(path)


def load_raw_news(ticker):
    """Load all raw articles for one stock, de-duplicated by article id.

    Needed because a query for `META,FB` can return an article under both
    symbols, and articles can repeat across yearly files.
    """
    rows = []
    for path in sorted(RAW_NEWS_DIR.glob(f"{ticker}_*.jsonl")):
        with path.open() as handle:
            rows.extend(json.loads(line) for line in handle)
    columns = ["id", "headline", "created_at", "updated_at", "symbols", "source"]
    frame = pd.DataFrame(rows, columns=columns)
    frame = frame.drop_duplicates(subset="id").reset_index(drop=True)
    frame.insert(0, "ticker", ticker)
    return frame


def check_api():
    """Make one request to confirm the keys, and report the plan's real rate limit."""
    params = {"symbols": "AAPL", "limit": 1, "sort": "asc", "start": "2016-01-04T00:00:00Z"}
    with requests.Session() as session:
        body, response_headers = get_page(session, load_keys(), params)
    article = (body.get("news") or [{}])[0]
    print("Keys work.")
    print("Rate limit per minute:", response_headers.get("X-RateLimit-Limit"))
    print("Earliest article found:", article.get("created_at"), "|", article.get("headline"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="test keys with one request")
    parser.add_argument("--tickers", nargs="+", default=TICKERS)
    first_year = pd.Timestamp(NEWS_START).year
    last_year = pd.Timestamp(NEWS_END).year
    parser.add_argument(
        "--years", nargs="+", type=int, default=list(range(first_year, last_year + 1))
    )
    args = parser.parse_args()

    if args.check:
        check_api()
        return

    headers = load_keys()
    RAW_NEWS_DIR.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for ticker in args.tickers:
            for year in args.years:
                path = RAW_NEWS_DIR / f"{ticker}_{year}.jsonl"
                if path.exists():
                    continue
                articles, requests_made = download_year(session, headers, ticker, year)
                save_year(path, articles)
                print(f"{ticker} {year}: {len(articles)} articles, {requests_made} requests")
                time.sleep(SECONDS_BETWEEN_REQUESTS)


if __name__ == "__main__":
    main()
