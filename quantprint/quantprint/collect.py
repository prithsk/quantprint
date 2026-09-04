"""Collect ground-truth logprob traces from local models under known conditions.

Runs on a Colab GPU. Each condition is (model, quantization). We generate with
greedy decoding by default so the chosen token is deterministic given the
weights, and we record only the top-k logprobs per step, matching what APIs
expose.

Usage:
    python -m quantprint.collect --model meta-llama/Llama-3.1-8B-Instruct \
        --quant nf4 --prompts prompts/probe_set.txt --out runs/llama8b_nf4.jsonl
"""
from __future__ import annotations

import argparse
import time

import torch

from .schema import Response, TokenObs, write_jsonl
from .prompts import load_prompts

QUANTS = ("fp16", "bf16", "int8", "nf4", "fp4")


def load_model(model_id: str, quant: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    kwargs = {"device_map": "auto"}
    if quant == "fp16":
        kwargs["torch_dtype"] = torch.float16
    elif quant == "bf16":
        kwargs["torch_dtype"] = torch.bfloat16
    elif quant == "int8":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif quant in ("nf4", "fp4"):
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant,
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        raise ValueError(f"unknown quant {quant}, expected one of {QUANTS}")

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return tok, model


@torch.no_grad()
def generate_with_topk(tok, model, prompt: str, k: int, max_new_tokens: int,
                       temperature: float) -> list[TokenObs]:
    """Greedy (temperature=0) or sampled generation, recording top-k logprobs per step."""
    device = next(model.parameters()).device
    if tok.chat_template:
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    else:
        text = prompt
    ids = tok(text, return_tensors="pt").to(device)
    input_ids = ids["input_ids"]
    past = None
    obs: list[TokenObs] = []
    eos = tok.eos_token_id
    cur = input_ids
    for _ in range(max_new_tokens):
        out = model(input_ids=cur, past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1].float()
        logprobs = torch.log_softmax(logits, dim=-1)
        top_lp, top_ix = torch.topk(logprobs, k)
        if temperature <= 0:
            nxt = top_ix[0]
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            nxt = torch.multinomial(probs, 1)[0]
        match = (top_ix == nxt).nonzero()
        rank = int(match[0, 0]) if len(match) else -1
        obs.append(TokenObs(topk_logprobs=[float(x) for x in top_lp], chosen_rank=rank))
        if eos is not None and int(nxt) == eos:
            break
        cur = nxt.view(1, 1)
    return obs


def collect(model_id: str, quant: str, prompt_path: str, out: str, k: int = 5,
            max_new_tokens: int = 64, temperature: float = 0.0, limit: int | None = None):
    tok, model = load_model(model_id, quant)
    prompts = load_prompts(prompt_path)
    if limit:
        prompts = prompts[:limit]
    condition = f"{model_id.split('/')[-1]}/{quant}"
    responses = []
    t0 = time.time()
    for i, (pid, p) in enumerate(prompts):
        toks = generate_with_topk(tok, model, p, k, max_new_tokens, temperature)
        responses.append(Response(
            prompt_id=pid, condition=condition, tokens=toks,
            meta={"model": model_id, "quant": quant, "k": k, "temperature": temperature},
        ))
        if (i + 1) % 10 == 0:
            print(f"{i+1}/{len(prompts)} prompts, {time.time()-t0:.0f}s")
    write_jsonl(out, responses)
    print(f"wrote {len(responses)} responses to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quant", required=True, choices=QUANTS)
    ap.add_argument("--prompts", default="prompts/probe_set.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    collect(a.model, a.quant, a.prompts, a.out, a.k, a.max_new_tokens, a.temperature, a.limit)


if __name__ == "__main__":
    main()
