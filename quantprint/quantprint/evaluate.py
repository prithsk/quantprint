"""Headline metric: samples-to-detect for every (claimed, actual) pair.

Train on run A, hold out run B (a separate collection over the same probe set),
then for each reference condition R and each actual condition C, stream B's
C-responses in random order and record when the monitor rejects R. Repeat
over shuffles and report the median and the false-alarm rate when C == R.

Usage:
    python -m quantprint.evaluate --train "runs/A_*.jsonl" --test "runs/B_*.jsonl" \
        --reference-run runs/REF_fp16.jsonl --trials 20 --json runs/eval.json
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np

from .train import load_runs, make_model
from .features import feature_matrix, reference_profile
from .detect import detection_curve


def evaluate(train, test, profile, trials=20, threshold=5.0, kind="gbdt", seed=0):
    X, y, pids, names = feature_matrix(train, profile=profile)
    m = make_model(kind)
    m.fit(X, y)
    bundle = {"model": m, "features": names, "labels": sorted(set(y)), "profile": profile}
    conds = sorted(set(r.condition for r in test))
    rng = random.Random(seed)
    table = {}
    for ref in conds:
        table[ref] = {}
        for actual in conds:
            stream = [r for r in test if r.condition == actual]
            hits = []
            for _ in range(trials):
                rng.shuffle(stream)
                res = detection_curve(bundle, ref, stream, threshold)
                hits.append(res["samples_to_detect"])
            flagged = [h for h in hits if h is not None]
            table[ref][actual] = {
                "flag_rate": len(flagged) / trials,
                "median_samples": float(np.median(flagged)) if flagged else None,
                "n_available": len(stream),
            }
    return table


def print_table(table):
    conds = list(table)
    w = max(len(c) for c in conds)
    print(f"{'claimed \\ actual':{w}s} " + " ".join(f"{c.split('/')[-1]:>10s}" for c in conds))
    for ref in conds:
        cells = []
        for actual in conds:
            c = table[ref][actual]
            if ref == actual:
                cells.append(f"FA {c['flag_rate']:.2f}".rjust(10))
            else:
                ms = c["median_samples"]
                cells.append((f"{ms:.0f}@{c['flag_rate']:.2f}" if ms else "miss").rjust(10))
        print(f"{ref:{w}s} " + " ".join(cells))
    print("cells: median samples-to-detect @ flag rate; diagonal: false-alarm rate (want 0)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--reference-run", nargs="+", required=True)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--threshold", type=float, default=5.0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    profile = reference_profile(load_runs(a.reference_run))
    table = evaluate(load_runs(a.train), load_runs(a.test), profile, a.trials, a.threshold)
    print_table(table)
    if a.json:
        json.dump(table, open(a.json, "w"), indent=2)


if __name__ == "__main__":
    main()
