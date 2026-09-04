"""Probe a list of providers and append one verdict row per provider to a
markdown ledger. State lives in a plain markdown file in the repo, on purpose.

providers.txt format, one per line:
    https://api.together.xyz/v1<TAB>meta-llama/Llama-3.1-8B-Instruct-Turbo<TAB>Llama-3.1-8B-Instruct/fp16
"""
from __future__ import annotations

import argparse
import datetime as dt
import os

import joblib

from .probe_api import probe_one
from .prompts import load_prompts
from .schema import Response
from .detect import detection_curve

HEADER = "| date | provider | model | claimed | verdict | suspect | evidence | n |\n|---|---|---|---|---|---|---|---|\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--providers", required=True)
    ap.add_argument("--clf", required=True)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--prompts", default="prompts/probe_set.txt")
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    key = os.environ["OPENAI_API_KEY"]
    bundle = joblib.load(a.clf)
    prompts = load_prompts(a.prompts)
    rows = []
    with open(a.providers) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            base, model, claimed = line.rstrip("\n").split("\t")
            stream = []
            for pid, p in prompts:
                toks = probe_one(base, key, model, p, a.k, 64, 0.0)
                stream.append(Response(prompt_id=pid, condition="unknown", tokens=toks))
            res = detection_curve(bundle, claimed, stream)
            fin = res["final"]
            verdict = "DRIFT" if fin["drifted"] else "consistent"
            rows.append(f"| {dt.date.today()} | {base} | {model} | {claimed} | {verdict} | "
                        f"{fin['suspect']} | {fin['score']:.2f} | {fin['n']} |\n")
    new = not os.path.exists(a.ledger)
    with open(a.ledger, "a") as f:
        if new:
            f.write("# Probe ledger\n\nEvidence is cumulative log-odds against the claimed condition; > 5 flags drift.\n\n" + HEADER)
        f.writelines(rows)
    print("".join(rows))


if __name__ == "__main__":
    main()
