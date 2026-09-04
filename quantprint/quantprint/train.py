"""Train a condition classifier and report the numbers that matter.

Holdout is by prompt, never by response. If the same prompt appears in train
and test under different conditions, the classifier can memorize prompt
identity and the accuracy is a lie.

Usage:
    python -m quantprint.train runs/*.jsonl --out models/clf.joblib
    python -m quantprint.train runs/*.jsonl --ablate
"""
from __future__ import annotations

import argparse
import json
import glob
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

from .schema import read_jsonl, Response
from .features import feature_matrix, reference_profile, GROUPS


def load_runs(paths: list[str]) -> list[Response]:
    out: list[Response] = []
    for pat in paths:
        for p in sorted(glob.glob(pat)):
            out.extend(r for r in read_jsonl(p) if r.tokens)
    if not out:
        sys.exit("no responses loaded")
    return out


def make_model(kind: str):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    if kind == "gbdt":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15)
    raise ValueError(kind)


def grouped_cv(X, y, groups, kind: str, n_splits: int = 5):
    labels = sorted(set(y))
    n_splits = min(n_splits, len(set(groups)))
    gkf = GroupKFold(n_splits=n_splits)
    y_pred = np.empty_like(y)
    for tr, te in gkf.split(X, y, groups):
        m = make_model(kind)
        m.fit(X[tr], y[tr])
        y_pred[te] = m.predict(X[te])
    acc = float((y_pred == y).mean())
    cm = confusion_matrix(y, y_pred, labels=labels)
    per = {lab: float(cm[i, i] / max(cm[i].sum(), 1)) for i, lab in enumerate(labels)}
    return acc, per, cm, labels


def report(acc, per, cm, labels, title="held-out (grouped by prompt)"):
    print(f"\n== {title} ==")
    print(f"accuracy: {acc:.3f}   chance: {1/len(labels):.3f}")
    for lab, a in per.items():
        print(f"  {lab:40s} recall {a:.3f}")
    w = max(len(l) for l in labels)
    print("confusion (rows=true, cols=pred):")
    for i, lab in enumerate(labels):
        print(f"  {lab:{w}s} " + " ".join(f"{v:4d}" for v in cm[i]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--model", default="gbdt", choices=["gbdt", "logreg"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--ablate", action="store_true", help="drop each feature group and re-score")
    ap.add_argument("--json", default=None, help="write metrics here")
    ap.add_argument("--reference", nargs="*", default=None,
                    help="jsonl runs of the reference condition, from a SEPARATE run, used to build "
                         "the per-prompt profile for delta features")
    a = ap.parse_args()

    responses = load_runs(a.runs)
    profile = reference_profile(load_runs(a.reference)) if a.reference else None
    if profile:
        print(f"reference profile over {len(profile)} prompts (paired features on)")
    X, y, pids, names = feature_matrix(responses, profile=profile)
    print(f"{len(responses)} responses, {len(set(y))} conditions, {X.shape[1]} features")
    for c in sorted(set(y)):
        print(f"  {c}: {(y==c).sum()}")

    acc, per, cm, labels = grouped_cv(X, y, pids, a.model)
    report(acc, per, cm, labels)
    metrics = {"accuracy": acc, "per_condition": per, "labels": labels, "n": len(responses)}

    if a.ablate:
        print("\n== ablation: accuracy with each group removed ==")
        metrics["ablation"] = {}
        for g in GROUPS:
            keep = tuple(x for x in GROUPS if x != g)
            Xg, _, _, _ = feature_matrix(responses, keep, profile=profile)
            acc_g, *_ = grouped_cv(Xg, y, pids, a.model)
            metrics["ablation"][g] = acc_g
            print(f"  without {g:10s} {acc_g:.3f}  (delta {acc_g-acc:+.3f})")

    if a.out:
        m = make_model(a.model)
        m.fit(X, y)
        joblib.dump({"model": m, "features": names, "labels": labels, "profile": profile}, a.out)
        print(f"\nsaved {a.out}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
