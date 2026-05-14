"""
sentiment.py — Dual-model sentiment inference.
Models are loaded lazily at first call and reused.
Called directly (not via run_in_executor) to avoid pickling issues.
"""

import json
import math
import time
from dataclasses import dataclass, field
from typing import List, Optional

from config import cfg

_pulse_pipeline     = None
_narrative_pipeline = None

SENTIMENT_TO_SCORE = {
    "Strong Sell": -2,
    "Sell":        -1,
    "Neutral":      0,
    "Buy":         +1,
    "Strong Buy":  +2,
}

NARRATIVE_PROMPT = """You are a financial sentiment analyst for speculative/hype stocks.
Read the Reddit post and output ONLY valid JSON with no extra text or markdown.

Required format:
{{
  "sentiment": "Strong Sell|Sell|Neutral|Buy|Strong Buy",
  "confidence": 0.0,
  "catalyst_mentioned": false,
  "catalyst_type": "launch|earnings|contract|partnership|other|none",
  "time_horizon_implied": "days|weeks|months|none",
  "sarcasm_detected": false,
  "reasoning": "one sentence max"
}}

Post: {text}"""

STEP_DECAY_BUCKETS = [
    (0,   6,   0.40),
    (6,   24,  0.35),
    (24,  72,  0.20),
    (72,  168, 0.05),
]


@dataclass
class SentimentResult:
    ticker:            str
    score:             float
    raw_scores:        List[float]
    post_count:        int
    avg_confidence:    float
    catalyst_detected: bool  = False
    catalyst_type:     str   = "none"
    sarcasm_rate:      float = 0.0
    reasoning_sample:  str   = ""
    timestamp:         float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Pulse — FinBERT
# ---------------------------------------------------------------------------

def _load_pulse():
    global _pulse_pipeline
    if _pulse_pipeline is not None:
        return _pulse_pipeline
    from transformers import pipeline as hf_pipeline
    device = 0 if cfg.pulse_device.startswith("cuda") else -1
    print(f"[Pulse] Loading {cfg.pulse_model} on {cfg.pulse_device}...")
    _pulse_pipeline = hf_pipeline(
        "text-classification",
        model=cfg.pulse_model,
        device=device,
        batch_size=64,
        truncation=True,
        max_length=128,
    )
    print("[Pulse] Ready.")
    return _pulse_pipeline


def _pulse_decay(age_minutes: float) -> float:
    lam = math.log(2) / cfg.pulse_half_life_minutes
    return math.exp(-lam * age_minutes)


def _finbert_to_score(label: str, confidence: float) -> float:
    label = label.lower()
    if label == "neutral":
        return 0.0
    direction = 1 if label == "positive" else -1
    if confidence >= 0.85:   return direction * 2.0
    elif confidence >= 0.65: return direction * 1.0
    else:                    return direction * 0.5


def run_pulse_sentiment(posts) -> Optional[SentimentResult]:
    if not posts:
        return None
    pipe  = _load_pulse()
    texts = [p.text[:512] for p in posts]
    try:
        results = pipe(texts, truncation=True, max_length=128)
    except Exception as e:
        print(f"[Pulse] Inference error: {e}")
        return None

    weighted_sum = weight_total = 0.0
    raw_scores = []
    for post, res in zip(posts, results):
        raw   = _finbert_to_score(res["label"], res["score"])
        w     = _pulse_decay(post.age_minutes) * post.source_weight
        weighted_sum += raw * w
        weight_total += w
        raw_scores.append(raw)

    final = weighted_sum / weight_total if weight_total > 0 else 0.0
    avg_c = sum(r["score"] for r in results) / len(results)
    return SentimentResult(
        ticker         = posts[0].ticker,
        score          = round(final, 3),
        raw_scores     = raw_scores,
        post_count     = len(posts),
        avg_confidence = round(avg_c, 3),
    )


# ---------------------------------------------------------------------------
# Narrative — Llama / Mistral
# ---------------------------------------------------------------------------

def _load_narrative():
    global _narrative_pipeline
    if _narrative_pipeline is not None:
        return _narrative_pipeline
    import torch
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer,
        BitsAndBytesConfig, pipeline as hf_pipeline,
    )
    print(f"[Narrative] Loading {cfg.narrative_model} (4-bit) on {cfg.narrative_device}...")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.narrative_model)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.narrative_model,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
    )
    _narrative_pipeline = hf_pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    print("[Narrative] Ready.")
    return _narrative_pipeline


def _step_weight(age_minutes: float) -> float:
    age_hours = age_minutes / 60.0
    for lo, hi, w in STEP_DECAY_BUCKETS:
        if lo <= age_hours < hi:
            return w
    return 0.0


def _parse_json(raw: str) -> Optional[dict]:
    try:
        start = raw.find("{")
        end   = raw.rfind("}") + 1
        if start == -1 or end == 0:
            return None
        return json.loads(raw[start:end])
    except json.JSONDecodeError:
        return None


def run_narrative_sentiment(posts) -> Optional[SentimentResult]:
    if not posts:
        return None
    pipe = _load_narrative()

    weighted_sum = weight_total = 0.0
    raw_scores = []
    catalysts  = []
    confidences = []
    sarcasm_count = 0
    reasoning_sample = ""

    for post in posts:
        prompt = NARRATIVE_PROMPT.format(text=post.text[:1500])
        try:
            out    = pipe(prompt)[0]["generated_text"][len(prompt):].strip()
            parsed = _parse_json(out)
        except Exception as e:
            print(f"[Narrative] Inference error post {post.id}: {e}")
            continue
        if not parsed:
            continue

        raw        = SENTIMENT_TO_SCORE.get(parsed.get("sentiment", "Neutral"), 0)
        confidence = float(parsed.get("confidence", 0.5))
        sarcasm    = bool(parsed.get("sarcasm_detected", False))
        if sarcasm:
            raw = -raw
            sarcasm_count += 1

        w = _step_weight(post.age_minutes) * post.source_weight * confidence
        weighted_sum += raw * w
        weight_total += w
        raw_scores.append(raw)
        confidences.append(confidence)
        if parsed.get("catalyst_mentioned"):
            catalysts.append(parsed.get("catalyst_type", "other"))
        if not reasoning_sample and parsed.get("reasoning"):
            reasoning_sample = parsed["reasoning"]

    if not raw_scores:
        return None

    final = weighted_sum / weight_total if weight_total > 0 else 0.0
    avg_c = sum(confidences) / len(confidences) if confidences else 0.5
    return SentimentResult(
        ticker            = posts[0].ticker,
        score             = round(final, 3),
        raw_scores        = raw_scores,
        post_count        = len(posts),
        avg_confidence    = round(avg_c, 3),
        catalyst_detected = len(catalysts) > 0,
        catalyst_type     = catalysts[0] if catalysts else "none",
        sarcasm_rate      = round(sarcasm_count / len(posts), 3),
        reasoning_sample  = reasoning_sample,
    )