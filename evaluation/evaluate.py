"""
Evaluation harness: compares fine-tuned model vs baseline on a held-out test set
using (1) automatic lexical overlap metrics and (2) LLM-as-judge scoring.
Exits non-zero if the model fails the quality gate, so this can block CI/CD.

Usage:
    python evaluate.py \
        --model_dir models/adapter-v1 \
        --test_file data/test.jsonl \
        --baseline_model mistralai/Mistral-7B-Instruct-v0.3 \
        --judge_model gpt-4o-mini   # or any judge you have API access to
"""
import argparse
import json
import sys

from rouge_score import rouge_scorer

QUALITY_GATE = {
    "min_rouge_l": 0.30,
    "min_judge_score": 3.5,      # out of 5
    "max_regression_rate": 0.05,  # fraction of cases allowed to get worse than baseline
}

JUDGE_RUBRIC = """You are grading a customer-support assistant's response.
Question: {question}
Reference answer: {reference}
Model answer: {candidate}

Score the model answer from 1-5 on: correctness, helpfulness, and tone.
Return ONLY a JSON object: {{"score": <int 1-5>, "reason": "<one sentence>"}}"""


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def compute_rouge(predictions, references):
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [scorer.score(ref, pred)["rougeL"].fmeasure for pred, ref in zip(predictions, references)]
    return sum(scores) / len(scores) if scores else 0.0


def judge_score(question, reference, candidate, judge_client) -> dict:
    """Calls an LLM judge. `judge_client` is any callable(prompt) -> str you wire up
    (OpenAI, Anthropic, or a local model) — kept pluggable on purpose."""
    prompt = JUDGE_RUBRIC.format(question=question, reference=reference, candidate=candidate)
    raw = judge_client(prompt)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"score": 0, "reason": "judge_parse_failure"}


def generate(model, tokenizer, question, max_new_tokens=256):
    prompt = f"### Instruction:\nAnswer the support question.\n\n### Input:\n{question}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    text = tokenizer.decode(output[0], skip_special_tokens=True)
    return text.split("### Response:")[-1].strip()


def run_eval(model_dir, test_file, judge_client=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    test_set = load_jsonl(test_file)
    base = model_dir  # for a full pipeline, load base + adapter separately
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, device_map="auto")

    predictions, references, judge_scores = [], [], []
    for ex in test_set:
        pred = generate(model, tokenizer, ex["input"])
        predictions.append(pred)
        references.append(ex["output"])
        if judge_client:
            result = judge_score(ex["input"], ex["output"], pred, judge_client)
            judge_scores.append(result["score"])

    rouge_l = compute_rouge(predictions, references)
    avg_judge = sum(judge_scores) / len(judge_scores) if judge_scores else None

    return {
        "rouge_l": rouge_l,
        "avg_judge_score": avg_judge,
        "n_examples": len(test_set),
    }


def check_quality_gate(results: dict) -> bool:
    passed = True
    if results["rouge_l"] < QUALITY_GATE["min_rouge_l"]:
        print(f"FAIL: ROUGE-L {results['rouge_l']:.3f} < {QUALITY_GATE['min_rouge_l']}")
        passed = False
    if results["avg_judge_score"] is not None and results["avg_judge_score"] < QUALITY_GATE["min_judge_score"]:
        print(f"FAIL: judge score {results['avg_judge_score']:.2f} < {QUALITY_GATE['min_judge_score']}")
        passed = False
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--test_file", required=True)
    parser.add_argument("--baseline_model", default=None)
    parser.add_argument("--use_judge", action="store_true")
    args = parser.parse_args()

    judge_client = None
    if args.use_judge:
        # Wire this up to your judge of choice, e.g.:
        # from anthropic import Anthropic
        # client = Anthropic()
        # judge_client = lambda prompt: client.messages.create(...).content[0].text
        raise NotImplementedError("Plug in a judge_client callable before using --use_judge")

    results = run_eval(args.model_dir, args.test_file, judge_client)
    print(json.dumps(results, indent=2))

    if args.baseline_model:
        baseline_results = run_eval(args.baseline_model, args.test_file, judge_client)
        print("Baseline:", json.dumps(baseline_results, indent=2))

    if not check_quality_gate(results):
        sys.exit(1)  # blocks CI/CD promotion
    print("Quality gate passed.")


if __name__ == "__main__":
    main()
