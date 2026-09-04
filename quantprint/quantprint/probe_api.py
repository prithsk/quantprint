"""Pull top-k logprobs from an OpenAI-compatible endpoint using the probe set.

Works against OpenAI, Together, Fireworks, Groq, vLLM, llama.cpp server, and
anything else that honors `logprobs` + `top_logprobs`. The output file has the
same schema as local ground truth with condition="unknown" (or whatever you
pass), so `detect.py` can run on it directly.

Usage:
    OPENAI_API_KEY=... python -m quantprint.probe_api \
        --base-url https://api.together.xyz/v1 \
        --model meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo \
        --out runs/together_llama8b_$(date +%F).jsonl
"""
from __future__ import annotations

import argparse
import os
import time

import requests

from .schema import Response, TokenObs, write_jsonl
from .prompts import load_prompts


def probe_one(base_url: str, api_key: str, model: str, prompt: str, k: int,
              max_tokens: int, temperature: float) -> list[TokenObs]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "logprobs": True,
        "top_logprobs": k,
    }
    r = requests.post(f"{base_url.rstrip('/')}/chat/completions",
                      headers={"Authorization": f"Bearer {api_key}"}, json=body, timeout=120)
    r.raise_for_status()
    content = r.json()["choices"][0]["logprobs"]["content"]
    obs = []
    for step in content:
        top = sorted((t["logprob"] for t in step["top_logprobs"]), reverse=True)[:k]
        if len(top) < k:
            top = top + [top[-1]] * (k - len(top))
        chosen = step["logprob"]
        rank = next((i for i, v in enumerate(top) if abs(v - chosen) < 1e-9), -1)
        obs.append(TokenObs(topk_logprobs=top, chosen_rank=rank))
    return obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", default="prompts/probe_set.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--condition", default="unknown")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--sleep", type=float, default=0.2)
    a = ap.parse_args()
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise SystemExit("set OPENAI_API_KEY")
    out = []
    for pid, p in load_prompts(a.prompts):
        toks = probe_one(a.base_url, key, a.model, p, a.k, a.max_tokens, a.temperature)
        out.append(Response(prompt_id=pid, condition=a.condition, tokens=toks,
                            meta={"model": a.model, "base_url": a.base_url, "ts": time.time()}))
        time.sleep(a.sleep)
    write_jsonl(a.out, out)
    print(f"wrote {len(out)} to {a.out}")


if __name__ == "__main__":
    main()
