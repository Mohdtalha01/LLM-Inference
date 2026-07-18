"""
Data preparation for LLM fine-tuning.

Takes raw support-ticket data (CSV with columns like `question`, `answer`)
and produces cleaned, deduplicated, instruction-formatted JSONL splits
ready for fine-tuning.

Usage:
    python prepare_data.py --input raw_tickets.csv --out_dir data/
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[EMAIL]"),
    (re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[PHONE]"),
    (re.compile(r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b"), "[CARD]"),
]

INSTRUCTION_TEMPLATE = {
    "instruction": "You are a helpful customer support assistant. "
                   "Answer the user's question clearly and concisely.",
    "input_key": "question",
    "output_key": "answer",
}


def scrub_pii(text: str) -> str:
    for pattern, replacement in PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def row_hash(question: str, answer: str) -> str:
    return hashlib.sha256(f"{question}|{answer}".encode()).hexdigest()


def clean_and_dedupe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["question", "answer"]).copy()
    df["question"] = df["question"].astype(str).str.strip().apply(scrub_pii)
    df["answer"] = df["answer"].astype(str).str.strip().apply(scrub_pii)

    # drop empty / too-short pairs
    df = df[(df["question"].str.len() > 5) & (df["answer"].str.len() > 5)]

    # dedupe on content hash
    df["_hash"] = df.apply(lambda r: row_hash(r["question"], r["answer"]), axis=1)
    df = df.drop_duplicates(subset="_hash").drop(columns="_hash")
    return df.reset_index(drop=True)


def to_instruction_format(row) -> dict:
    return {
        "instruction": INSTRUCTION_TEMPLATE["instruction"],
        "input": row["question"],
        "output": row["answer"],
    }


def write_jsonl(records, path: Path):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to raw CSV with question/answer columns")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--test_size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)
    df = clean_and_dedupe(df)
    print(f"Clean, deduped examples: {len(df)}")

    records = [to_instruction_format(r) for _, r in df.iterrows()]

    train_val, test = train_test_split(records, test_size=args.test_size, random_state=args.seed)
    train, val = train_test_split(
        train_val, test_size=args.val_size / (1 - args.test_size), random_state=args.seed
    )

    write_jsonl(train, out_dir / "train.jsonl")
    write_jsonl(val, out_dir / "val.jsonl")
    write_jsonl(test, out_dir / "test.jsonl")

    print(f"train={len(train)} val={len(val)} test={len(test)}")
    print(f"Wrote splits to {out_dir}")


if __name__ == "__main__":
    main()
