"""Turn a Response (sequence of top-k logprob vectors) into a fixed feature vector.

Feature groups are named so `train.py --ablate` can drop each one and report
what it costs. Hypothesis behind each group:

  margin     quantization noise perturbs logits by roughly a fixed scale, so the
             top1-top2 gap distribution shifts.
  entropy    truncated entropy over the top-k mass; noise flattens distributions.
  tailmass   how much probability lives outside the top-k; noisy logits leak mass.
  ranks      how often the chosen token is not rank 0 (only informative when sampling).
  gaps       consecutive gaps lp[i]-lp[i+1] for i>0; the deep shape of the head.
  quantgrid  fine-grained histogram of logprob values. Low-precision compute
             (fp16 accumulators, int8 matmul) can leave the value distribution lumpy.
  length     response length in tokens.
"""
from __future__ import annotations

import numpy as np

from .schema import Response

GROUPS = ("margin", "entropy", "tailmass", "ranks", "gaps", "quantgrid", "length")

_QS = (0.05, 0.25, 0.5, 0.75, 0.95)


def _summ(x: np.ndarray, prefix: str) -> dict[str, float]:
    if x.size == 0:
        x = np.zeros(1)
    d = {f"{prefix}_mean": float(x.mean()), f"{prefix}_std": float(x.std())}
    for q, v in zip(_QS, np.quantile(x, _QS)):
        d[f"{prefix}_q{int(q*100):02d}"] = float(v)
    return d


def featurize(r: Response, groups: tuple[str, ...] = GROUPS) -> dict[str, float]:
    if not r.tokens:
        raise ValueError(f"empty response {r.prompt_id}")
    lp = np.array([t.topk_logprobs for t in r.tokens], dtype=np.float64)  # (T, k)
    k = lp.shape[1]
    p = np.exp(lp)
    f: dict[str, float] = {}

    if "margin" in groups and k >= 2:
        f.update(_summ(lp[:, 0] - lp[:, 1], "margin"))
        f.update(_summ(lp[:, 0], "top1lp"))
        f["frac_confident"] = float((p[:, 0] > 0.9).mean())
        f["frac_uncertain"] = float((p[:, 0] < 0.5).mean())

    if "entropy" in groups:
        pn = p / np.clip(p.sum(1, keepdims=True), 1e-12, None)
        ent = -(pn * np.log(np.clip(pn, 1e-12, None))).sum(1)
        f.update(_summ(ent, "ent"))

    if "tailmass" in groups:
        tail = np.clip(1.0 - p.sum(1), 0.0, 1.0)
        f.update(_summ(tail, "tail"))
        f.update(_summ(np.log(np.clip(tail, 1e-9, None)), "logtail"))

    if "ranks" in groups:
        ranks = np.array([t.chosen_rank for t in r.tokens])
        f["rank_nontop"] = float((ranks != 0).mean())
        f["rank_outside"] = float((ranks < 0).mean())
        f["rank_mean_in"] = float(ranks[ranks >= 0].mean()) if (ranks >= 0).any() else 0.0

    if "gaps" in groups and k >= 3:
        gaps = lp[:, :-1] - lp[:, 1:]  # (T, k-1)
        for i in range(1, k - 1):
            f.update(_summ(gaps[:, i], f"gap{i}"))
        f.update(_summ(lp[:, -1], "botlp"))

    if "quantgrid" in groups:
        # value histogram over all top-k logprobs in a fixed range
        edges = np.linspace(-12, 0, 25)
        h, _ = np.histogram(lp.ravel(), bins=edges)
        h = h / max(h.sum(), 1)
        for i, v in enumerate(h):
            f[f"grid{i:02d}"] = float(v)
        # lumpiness: how much of the mass sits on a coarse grid, a low-precision tell
        frac = np.abs(lp.ravel() * 64 - np.round(lp.ravel() * 64))
        f["lump64"] = float((frac < 0.05).mean())

    if "length" in groups:
        f["n_tokens"] = float(len(r.tokens))

    return f


def reference_profile(refs: list[Response], groups=GROUPS) -> dict[str, dict[str, float]]:
    """Per-prompt mean feature vector from reference-condition responses.

    Must come from a separate run than the training data, so the reference
    class is not identifiable by an exact-zero delta.
    """
    acc: dict[str, list[dict]] = {}
    for r in refs:
        acc.setdefault(r.prompt_id, []).append(featurize(r, groups))
    prof = {}
    for pid, rows in acc.items():
        prof[pid] = {n: float(np.mean([row[n] for row in rows])) for n in rows[0]}
    return prof


def featurize_paired(r: Response, profile: dict[str, dict[str, float]] | None,
                     groups=GROUPS) -> dict[str, float]:
    """Raw features plus deltas against the reference profile for this prompt.

    A prompt missing from the profile gets delta features of 0 and a flag, so a
    monitor can still run on prompts outside the probe set (with less power).
    """
    f = featurize(r, groups)
    if profile is None:
        return f
    ref = profile.get(r.prompt_id)
    out = dict(f)
    out["has_ref"] = 1.0 if ref is not None else 0.0
    for n, v in f.items():
        out["d_" + n] = (v - ref[n]) if ref is not None else 0.0
    return out


def feature_matrix(responses: list[Response], groups=GROUPS, profile=None):
    rows = [featurize_paired(r, profile, groups) for r in responses]
    names = sorted(rows[0].keys())
    X = np.array([[row[n] for n in names] for row in rows])
    y = np.array([r.condition for r in responses])
    pids = np.array([r.prompt_id for r in responses])
    return X, y, pids, names
