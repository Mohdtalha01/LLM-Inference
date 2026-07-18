"""
FastAPI inference service for the fine-tuned support assistant.
Logs every request/response for downstream monitoring and drift detection.
"""
import json
import time
import uuid
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "models/adapter-v1"
LOG_PATH = Path("deployment/logs/requests.jsonl")
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Support LLM Inference API")

tokenizer = None
model = None


class ChatRequest(BaseModel):
    question: str
    max_new_tokens: int = 256


class FeedbackRequest(BaseModel):
    request_id: str
    rating: int  # 1 (bad) - 5 (great)
    comment: str | None = None


@app.on_event("startup")
def load_model():
    global tokenizer, model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, device_map="auto", torch_dtype=torch.bfloat16
    )


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/chat")
def chat(req: ChatRequest):
    if model is None:
        raise HTTPException(503, "Model not loaded")

    request_id = str(uuid.uuid4())
    start = time.time()

    prompt = f"### Instruction:\nAnswer the support question.\n\n### Input:\n{req.question}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=req.max_new_tokens, do_sample=False)
    text = tokenizer.decode(output[0], skip_special_tokens=True)
    answer = text.split("### Response:")[-1].strip()

    latency_ms = (time.time() - start) * 1000

    log_entry = {
        "request_id": request_id,
        "timestamp": time.time(),
        "question": req.question,
        "answer": answer,
        "latency_ms": latency_ms,
        "input_tokens": int(inputs["input_ids"].shape[1]),
        "output_tokens": int(output.shape[1] - inputs["input_ids"].shape[1]),
    }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return {"request_id": request_id, "answer": answer, "latency_ms": round(latency_ms, 1)}


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    feedback_path = Path("deployment/logs/feedback.jsonl")
    with open(feedback_path, "a") as f:
        f.write(json.dumps(req.dict()) + "\n")
    return {"status": "recorded"}
