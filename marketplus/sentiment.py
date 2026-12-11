"""Score every unique headline once with FinBERT and cache the scores to disk.

Score = P(positive) - P(negative), so it runs from -1 to +1.
Writes data/processed/sentiment_scores.csv with one row per article id.
The run is resumable: ids already in the file are skipped, so nothing is rescored.

Run: python -m marketplus.sentiment [--limit 1000]
"""

import argparse
import time

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from marketplus.config import PROCESSED_DIR

MODEL_NAME = "ProsusAI/finbert"  # Used as is, no fine-tuning (fixed decision).
SCORES_FILE = PROCESSED_DIR / "sentiment_scores.csv"
BATCH_SIZE = 64
SAVE_EVERY = 50  # batches between appends to disk


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(device):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device).eval()
    # Read label positions from the model config instead of assuming an order.
    label_index = {label.lower(): int(i) for i, label in model.config.id2label.items()}
    return tokenizer, model, label_index


@torch.no_grad()
def score_batch(texts, tokenizer, model, label_index, device):
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
    probs = torch.softmax(model(**tokens.to(device)).logits, dim=-1).cpu()
    pos = probs[:, label_index["positive"]]
    neg = probs[:, label_index["negative"]]
    neu = probs[:, label_index["neutral"]]
    return pd.DataFrame({"p_pos": pos, "p_neg": neg, "p_neu": neu, "score": pos - neg})


def unique_headlines():
    headlines = pd.read_csv(PROCESSED_DIR / "headlines.csv", usecols=["id", "headline"])
    # An article tagged with several stocks appears once per stock; score it once.
    unique = headlines.drop_duplicates("id").copy()
    unique["headline"] = unique["headline"].fillna("").astype(str)
    return unique


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="score only this many new headlines (test run)")
    args = parser.parse_args()

    todo = unique_headlines()
    if SCORES_FILE.exists():
        done_ids = set(pd.read_csv(SCORES_FILE, usecols=["id"])["id"])
        todo = todo[~todo["id"].isin(done_ids)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"Headlines to score: {len(todo)}")
    if todo.empty:
        return

    device = pick_device()
    tokenizer, model, label_index = load_model(device)
    print(f"Device: {device}, labels: {model.config.id2label}")

    pending, started = [], time.time()
    for n, start in enumerate(range(0, len(todo), BATCH_SIZE), start=1):
        chunk = todo.iloc[start : start + BATCH_SIZE]
        scores = score_batch(chunk["headline"].tolist(), tokenizer, model, label_index, device)
        scores.insert(0, "id", chunk["id"].to_numpy())
        pending.append(scores)
        if n % SAVE_EVERY == 0 or start + BATCH_SIZE >= len(todo):
            out = pd.concat(pending)
            out.to_csv(SCORES_FILE, mode="a", header=not SCORES_FILE.exists(), index=False)
            pending = []
            done = min(start + BATCH_SIZE, len(todo))
            rate = done / (time.time() - started)
            print(f"{done}/{len(todo)} scored, {rate:.0f}/s", flush=True)


if __name__ == "__main__":
    main()
