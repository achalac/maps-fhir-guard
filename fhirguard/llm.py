"""Minimal client for any OpenAI-compatible chat endpoint, plus JSON parsing."""
import json
import math
import os
import re
import time

import requests

from .common import CONFIG


def chat(model_key, messages, temperature=0.0, seed=0, **options):
    """Return text, mean token probability (confidence), token counts and latency for one request."""
    cfg = CONFIG["models"][model_key]
    headers = {}
    if cfg.get("api_key_env"):
        headers["Authorization"] = f"Bearer {os.environ[cfg['api_key_env']]}"
    start = time.perf_counter()
    r = requests.post(f"{cfg['base_url']}/chat/completions", headers=headers, timeout=900, json={
        "model": cfg["name"], "messages": messages, "temperature": temperature, "seed": seed,
        "max_tokens": CONFIG["conversion"]["max_tokens"], "logprobs": True, **options})
    r.raise_for_status()
    body = r.json()
    usage, choice = body.get("usage", {}), body["choices"][0]
    tokens = (choice.get("logprobs") or {}).get("content") or []
    return {"text": choice["message"]["content"] or "", **({"tokens": tokens} if "top_logprobs" in options else {}),
            "confidence": math.exp(sum(t["logprob"] for t in tokens) / len(tokens)) if tokens else None,
            "seconds": time.perf_counter() - start,
            "tokens_in": usage.get("prompt_tokens", 0), "tokens_out": usage.get("completion_tokens", 0)}


def parse_json(text):
    """First JSON object in the answer, or None."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start = text.find("{")
    if start < 0:
        return None
    try:
        return json.JSONDecoder().raw_decode(text[start:])[0]
    except ValueError:
        return None
