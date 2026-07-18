"""
Lightweight monitoring over the production request logs:
- latency / throughput summary
- token-cost estimate
- input drift vs. training distribution (embedding-based)
- feedback aggregation (thumbs up/down rate)

Run on a schedule (see .github/workflows/retrain.yml) or ad hoc.

Usage:
    python monitor.py --logs deployment/logs/requests.jsonl \
        --feedback deployment/logs/feedback.jsonl \
        --train_file data/train.jsonl
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

DRIFT_THRESHOLD = 0.25  # cosine-distance shift that triggers an alert
COST_PER_1K_TOKENS = 0.002  # placeholder for whatever infra you're on


def load_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def latency_summary(logs):
    if not logs:
        return {}
    latencies = [entry["latency_ms"] for entry in logs]
    return {
        "count": len(latencies),
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
    }


def cost_summary(logs):
    total_tokens = sum(entry.get("input_tokens", 0) + entry.get("output_tokens", 0) for entry in logs)
    return {
        "total_tokens": total_tokens,
        "estimated_cost_usd": round(total_tokens / 1000 * COST_PER_1K_TOKENS, 4),
    }


def feedback_summary(feedback):
    if not feedback:
        return {}
    ratings = [f["rating"] for f in feedback]
    negative_rate = sum(1 for r in ratings if r <= 2) / len(ratings)
    return {
        "avg_rating": round(sum(ratings) / len(ratings), 2),
        "negative_rate": round(negative_rate, 3),
        "n_feedback": len(ratings),
    }


def simple_drift_check(logs, train_file, tokenizer_name="bert-base-uncased"):
    """
    Rough drift signal: compare avg question length / vocabulary distribution
    of live traffic vs. training data. Swap for embedding-based drift
    (e.g. cosine distance on sentence-transformer vectors) for a production setup.
    """
    if not logs or not Path(train_file).exists():
        return {}

    live_questions = [entry["question"] for entry in logs]
    train_data = load_jsonl(train_file)
    train_questions = [ex["input"] for ex in train_data]

    def avg_len(texts):
        return sum(len(t.split()) for t in texts) / len(texts) if texts else 0

    def vocab(texts, top_n=200):
        words = Counter()
        for t in texts:
            words.update(t.lower().split())
        return set(w for w, _ in words.most_common(top_n))

    live_vocab, train_vocab = vocab(live_questions), vocab(train_questions)
    overlap = len(live_vocab & train_vocab) / len(live_vocab | train_vocab) if live_vocab or train_vocab else 1.0

    return {
        "avg_len_live": round(avg_len(live_questions), 1),
        "avg_len_train": round(avg_len(train_questions), 1),
        "vocab_overlap": round(overlap, 3),
        "drift_alert": overlap < (1 - DRIFT_THRESHOLD),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", required=True)
    parser.add_argument("--feedback", default=None)
    parser.add_argument("--train_file", default=None)
    args = parser.parse_args()

    logs = load_jsonl(args.logs)
    feedback = load_jsonl(args.feedback) if args.feedback else []

    report = {
        "latency": latency_summary(logs),
        "cost": cost_summary(logs),
        "feedback": feedback_summary(feedback),
    }
    if args.train_file:
        report["drift"] = simple_drift_check(logs, args.train_file)

    print(json.dumps(report, indent=2))

    # Exit non-zero to signal an alert condition to CI/alerting
    if report.get("drift", {}).get("drift_alert") or report["feedback"].get("negative_rate", 0) > 0.15:
        print("ALERT: quality/drift signal exceeded threshold — consider retraining.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
