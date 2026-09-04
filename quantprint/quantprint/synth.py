"""Synthetic traces for testing the pipeline plumbing. NOT a substitute for real
ground truth; the noise model here is a guess and the real signal may differ.

Model: each prompt has a base logit vector per step. Each condition adds
Gaussian noise of a condition-specific scale plus a bias on how peaked the
distribution is. That mimics the crude story "lower precision = noisier logits".
"""
from __future__ import annotations

import numpy as np

from .schema import Response, TokenObs

CONDS = {
    "toy/fp16": {"noise": 0.00, "temp": 1.00},
    "toy/int8": {"noise": 0.08, "temp": 1.02},
    "toy/nf4":  {"noise": 0.25, "temp": 1.06},
}


JITTER = 0.02  # run-to-run nondeterminism (batching, kernels) even at fixed condition


def make(n_prompts=60, steps=40, k=5, vocab=200, seed=0, conds=CONDS, extra_noise=0.0,
         prompt_seed=1234):
    """`prompt_seed` fixes prompt content; `seed` varies the run. Two calls with the
    same prompt_seed and different seed are two runs over the same probe set."""
    rng = np.random.default_rng(seed)
    base = np.random.default_rng(prompt_seed).normal(0, 2.5, size=(n_prompts, steps, vocab))
    out = []
    for pi in range(n_prompts):
        for cname, c in conds.items():
            toks = []
            for s in range(steps):
                z = base[pi, s] / c["temp"] + rng.normal(0, c["noise"] + extra_noise + JITTER, vocab)
                lp = z - np.logaddexp.reduce(z)
                top = np.sort(lp)[::-1][:k]
                toks.append(TokenObs(topk_logprobs=[float(x) for x in top], chosen_rank=0))
            out.append(Response(prompt_id=f"p{pi:03d}", condition=cname, tokens=toks))
    return out
