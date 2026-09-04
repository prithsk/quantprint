"""Drift detection against a reference condition.

Given a trained classifier and a stream of responses from a server that
claims to be condition R, we accumulate evidence with a log-likelihood ratio
test between R and the best alternative. We report the sample index at which
the evidence crosses a threshold. That number, samples-to-detect, is the
metric an auditor cares about: how many API calls does it cost to catch a
provider swapping quants.

Also exposes `detection_curve` for offline evaluation: given labeled
responses from a drifted condition, how quickly is R rejected.

Usage:
    python -m quantprint.detect --clf models/clf.joblib --reference "Llama-3.1-8B-Instruct/fp16" \
        --stream runs/api_probe.jsonl
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import joblib

from .schema import read_jsonl, Response
from .features import featurize_paired


class DriftMonitor:
    def __init__(self, bundle: dict, reference: str, threshold: float = 5.0, eps: float = 0.02,
                 clip: float = 3.0):
        self.model = bundle["model"]
        self.names = bundle["features"]
        self.profile = bundle.get("profile")
        self.clip = clip                # max evidence one sample may contribute
        self.labels = list(self.model.classes_)
        if reference not in self.labels:
            raise ValueError(f"reference {reference!r} not in {self.labels}")
        self.ref_ix = self.labels.index(reference)
        self.threshold = threshold      # log-odds units. 5 ~ 150:1
        self.eps = eps
        self.llr = np.zeros(len(self.labels))   # cumulative log(p_alt/p_ref) per alternative
        self.n = 0
        self.history: list[float] = []

    def _vec(self, r: Response) -> np.ndarray:
        f = featurize_paired(r, self.profile)
        return np.array([[f[n] for n in self.names]])

    def update(self, r: Response) -> dict:
        p = self.model.predict_proba(self._vec(r))[0]
        p = np.clip(p, self.eps, 1 - self.eps)
        p = p / p.sum()
        step = np.clip(np.log(p) - np.log(p[self.ref_ix]), -self.clip, self.clip)
        self.llr += step
        self.llr[self.ref_ix] = 0.0
        # CUSUM-style floor so old evidence for the reference cannot mask a later swap
        self.llr = np.maximum(self.llr, -self.threshold)
        self.n += 1
        best = int(np.argmax(self.llr))
        score = float(self.llr[best])
        self.history.append(score)
        return {
            "n": self.n,
            "score": score,
            "suspect": self.labels[best] if score > 0 else self.labels[self.ref_ix],
            "drifted": bool(score > self.threshold),
        }


def detection_curve(bundle, reference: str, stream: list[Response], threshold=5.0) -> dict:
    """Run monitor over a stream; return first index where drift is flagged (or None)."""
    mon = DriftMonitor(bundle, reference, threshold)
    first = None
    last = None
    for r in stream:
        last = mon.update(r)
        if last["drifted"] and first is None:
            first = last["n"]
    return {"samples_to_detect": first, "final": last, "history": mon.history}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clf", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--stream", required=True)
    ap.add_argument("--threshold", type=float, default=5.0)
    a = ap.parse_args()
    bundle = joblib.load(a.clf)
    stream = [r for r in read_jsonl(a.stream) if r.tokens]
    res = detection_curve(bundle, a.reference, stream, a.threshold)
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
