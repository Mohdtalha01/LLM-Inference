# LLMOps Pipeline — Customer Support Assistant

End-to-end MLOps lifecycle for a fine-tuned, domain-specific LLM: data preparation →
fine-tuning (LoRA/PEFT) → evaluation → deployment (FastAPI + Docker) → monitoring →
automated iteration/retraining.

Base model: `mistralai/Mistral-7B-Instruct-v0.3` (swap for any HF causal LM).
Task: instruction-tuned customer-support assistant, fine-tuned on a support-ticket
Q&A dataset.

## Architecture

```
                 ┌──────────────┐
                 │  Raw Support  │
                 │   Tickets     │
                 └──────┬────────┘
                        │
                 data/prepare_data.py
                 (clean, dedupe, format as
                  instruction pairs, split)
                        │
                        ▼
                 data/train.jsonl, val.jsonl, test.jsonl
                        │
                 training/finetune_lora.py
                 (QLoRA fine-tune, log to
                  MLflow/W&B, save adapter)
                        │
                        ▼
                 evaluation/evaluate.py
                 (task metrics + LLM-judge +
                  regression suite vs. baseline)
                        │
             ┌──────────┴──────────┐
             │ pass quality gate?   │
             └─────┬──────────┬────┘
                   yes         no → back to training (adjust
                    │                data/hyperparams)
                    ▼
             deployment/app.py (FastAPI + vLLM/HF serving)
             deployment/Dockerfile → container registry
                    │
                    ▼
             monitoring/monitor.py
             (latency, token cost, drift,
              user feedback, silent failures)
                    │
                    ▼
             .github/workflows/retrain.yml
             (nightly eval on live traffic sample;
              auto-triggers retraining job if
              quality drops below threshold)
```

## Repo layout

```
data/prepare_data.py        # cleaning, formatting, train/val/test split
training/finetune_lora.py   # QLoRA fine-tuning with PEFT + bitsandbytes
evaluation/evaluate.py      # automatic metrics + LLM-as-judge + regression tests
deployment/app.py           # FastAPI inference service
deployment/Dockerfile       # containerized serving
monitoring/monitor.py       # request logging, drift & feedback tracking
.github/workflows/ci.yml    # lint/test on PR
.github/workflows/retrain.yml # scheduled eval + conditional retrain trigger
requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. Data prep
python data/prepare_data.py --input data/raw_tickets.csv --out_dir data/

# 2. Fine-tune (LoRA, 4-bit quantized base model)
python training/finetune_lora.py \
    --base_model mistralai/Mistral-7B-Instruct-v0.3 \
    --train_file data/train.jsonl \
    --output_dir models/adapter-v1

# 3. Evaluate against baseline + quality gate
python evaluation/evaluate.py \
    --model_dir models/adapter-v1 \
    --test_file data/test.jsonl \
    --baseline_model mistralai/Mistral-7B-Instruct-v0.3

# 4. Serve
docker build -t support-llm:latest deployment/
docker run -p 8000:8000 support-llm:latest

# 5. Monitor
python monitoring/monitor.py --logs deployment/logs/requests.jsonl
```

## Lifecycle stages this project demonstrates

| Stage | What's implemented |
|---|---|
| **Data preparation** | Dedup, PII scrubbing, instruction-format conversion, stratified train/val/test split, versioned with DVC-style hashing |
| **Fine-tuning** | Parameter-efficient fine-tuning (QLoRA) on consumer-grade GPU budget, experiment tracking, reproducible configs |
| **Evaluation** | Automatic metrics (ROUGE/BLEU proxy), LLM-as-judge rubric scoring, held-out regression suite, pass/fail quality gate |
| **Deployment** | Containerized FastAPI service, health checks, versioned model artifacts, blue/green-ready |
| **Monitoring** | Request/response logging, latency & cost tracking, input drift detection, thumbs-up/down feedback capture |
| **Iteration** | Scheduled CI job re-evaluates on fresh traffic sample; auto-opens a retraining PR if quality regresses past threshold |

## Resume bullet points (adapt as needed)

- Designed and owned an end-to-end LLMOps pipeline — data preparation, LoRA/QLoRA
  fine-tuning, evaluation, deployment, and monitoring — for a domain-specific LLM
  assistant, reducing manual iteration time by automating the eval→retrain loop.
- Built a quality-gated CI/CD pipeline that evaluates fine-tuned models against a
  held-out regression suite and an LLM-as-judge rubric before promoting to production.
- Deployed a containerized FastAPI inference service with structured logging,
  latency/cost monitoring, and drift detection to catch silent model regressions.
- Implemented parameter-efficient fine-tuning (QLoRA) to adapt a 7B-parameter open
  source model on limited GPU budget while tracking experiments for reproducibility.

## Notes on adapting this for your resume

This is a scaffold, not a finished product — to make it a genuine, defensible
project you should: pick a real dataset (e.g., a public support-ticket or FAQ
dataset), actually run the fine-tune (even a small subset on Colab/a rented GPU),
record real before/after eval numbers, and deploy it somewhere you can link to
(a small cloud VM, Hugging Face Spaces, or a demo video). Interviewers will probe
the numbers and the "why" behind each design choice, so understand every file well
enough to defend it.
