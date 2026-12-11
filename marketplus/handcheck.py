"""Pick headlines near the market close for the week 1 hand-check.

Writes data/processed/handcheck.csv. The sample is fixed, so reruns match.

Run: python -m marketplus.handcheck
"""

import pandas as pd

from marketplus.config import MARKET_TZ, PRICE_START, PROCESSED_DIR, STUDY_END
from marketplus.trading_calendar import market_closes

SEED = 42


def load_headlines():
    frame = pd.read_csv(PROCESSED_DIR / "headlines.csv", parse_dates=["trading_day"])
    frame["available_at"] = pd.to_datetime(frame["available_at"], utc=True).dt.tz_convert(MARKET_TZ)
    return frame


def add_close_context(frame, closes):
    """Find the close on the headline's own calendar date, and the time to it."""
    frame = frame.copy()
    frame["local_date"] = frame["available_at"].dt.tz_localize(None).dt.normalize()
    close_by_day = closes.set_index("trading_day")["close"]
    frame["same_day_close"] = frame["local_date"].map(close_by_day)
    frame["minutes_from_close"] = (
        frame["available_at"] - frame["same_day_close"]
    ).dt.total_seconds() / 60
    frame["weekday"] = frame["available_at"].dt.day_name()
    return frame


def pick(frame, case, condition):
    rows = frame[condition]
    if rows.empty:
        print(f"No headline found for: {case}")
        return rows
    return rows.sample(1, random_state=SEED).assign(case=case)


def main():
    closes = market_closes(PRICE_START, STUDY_END)
    frame = add_close_context(load_headlines(), closes)
    study = frame[frame["trading_day"] >= "2016-01-01"]

    minutes = study["minutes_from_close"]
    month = study["available_at"].dt.month
    summer = month.isin([6, 7, 8])
    winter = month.isin([12, 1, 2])
    weekday = study["weekday"].isin(["Monday", "Tuesday", "Wednesday", "Thursday"])
    early_close = study["same_day_close"].dt.hour.eq(13)
    no_session = study["same_day_close"].isna()
    weekend = study["weekday"].isin(["Saturday", "Sunday"])

    samples = [
        pick(study, "Summer, just before close", summer & minutes.between(-3, 0)),
        pick(study, "Summer, just after close", summer & weekday & minutes.between(0, 3, "right")),
        pick(study, "Winter, just before close", winter & minutes.between(-3, 0)),
        pick(study, "Winter, just after close", winter & weekday & minutes.between(0, 3, "right")),
        pick(study, "Closest to exact close", minutes.abs() < 0.5),
        pick(study, "Friday, after close", study["weekday"].eq("Friday") & minutes.between(0, 10, "right")),
        pick(study, "Weekend", weekend),
        pick(study, "Market holiday on a weekday", no_session & ~weekend),
        pick(study, "Early close, before 1:00 pm", early_close & minutes.between(-30, 0)),
        pick(study, "Early close, 1:00 to 4:00 pm", early_close & minutes.between(0, 180, "right")),
    ]
    sample = pd.concat(samples, ignore_index=True)

    columns = ["case", "ticker", "created_at", "available_at", "weekday", "trading_day", "headline"]
    sample[columns].to_csv(PROCESSED_DIR / "handcheck.csv", index=False)
    for number, row in sample.iterrows():
        print(f"{number + 1}. {row['case']} [{row['ticker']}]")
        print(f"   created_at (UTC): {row['created_at']}")
        print(f"   New York time:    {row['available_at']:%a %Y-%m-%d %H:%M:%S %Z}")
        print(f"   assigned day:     {row['trading_day']:%a %Y-%m-%d}")
        print(f"   headline:         {row['headline'][:90]}")


if __name__ == "__main__":
    main()
