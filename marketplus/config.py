"""Project-wide constants and paths. Fixed decisions from CLAUDE.md live here."""

from pathlib import Path

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "WMT", "XOM", "JPM"]
MARKET_TICKER = "SPY"  # A market feature only, never a target.

# Meta traded as FB until June 2022, and Alphabet has two share classes.
# Each article can carry either symbol, so both are queried.
NEWS_SYMBOLS = {ticker: ticker for ticker in TICKERS}
NEWS_SYMBOLS["META"] = "META,FB"
NEWS_SYMBOLS["GOOGL"] = "GOOGL,GOOG"

STUDY_START = "2016-01-01"
STUDY_END = "2026-09-30"
# Rolling features need history on the first study day.
PRICE_START = "2015-01-01"
NEWS_START = "2015-12-01"
# Alpaca's start and end filter on updated_at, not created_at, so an article
# written during the study but edited later only appears past STUDY_END.
NEWS_END = "2026-10-30"

MARKET_TZ = "America/New_York"
EXCHANGE = "XNYS"

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_PRICES_DIR = DATA_DIR / "raw" / "prices"
RAW_NEWS_DIR = DATA_DIR / "raw" / "news"
PROCESSED_DIR = DATA_DIR / "processed"
ENV_FILE = ROOT / ".env"
