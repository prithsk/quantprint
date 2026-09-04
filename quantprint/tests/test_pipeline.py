import numpy as np
from quantprint.synth import make, CONDS
from quantprint.features import feature_matrix, featurize, reference_profile, GROUPS
from quantprint.train import grouped_cv, make_model
from quantprint.detect import detection_curve
from quantprint.schema import write_jsonl, read_jsonl


def _profile(seed):
    ref_run = [r for r in make(n_prompts=60, steps=40, seed=seed) if r.condition == "toy/fp16"]
    return reference_profile(ref_run)


def test_schema_roundtrip(tmp_path):
    rs = make(n_prompts=3, steps=5)
    p = tmp_path / "x.jsonl"
    write_jsonl(str(p), rs)
    back = list(read_jsonl(str(p)))
    assert len(back) == len(rs)
    assert back[0].tokens[0].topk_logprobs == rs[0].tokens[0].topk_logprobs


def test_features_are_finite_and_stable():
    rs = make(n_prompts=2, steps=10)
    f = featurize(rs[0])
    assert all(np.isfinite(v) for v in f.values())
    assert featurize(rs[0]) == f
    for g in GROUPS:
        assert featurize(rs[0], (g,))


def test_unpaired_is_weak_paired_is_strong():
    # documents the design decision: absolute features are prompt-dominated
    rs = make(n_prompts=60, steps=40, seed=0)
    X, y, pids, _ = feature_matrix(rs)
    acc_raw, *_ = grouped_cv(X, y, pids, "gbdt")
    Xp, y, pids, _ = feature_matrix(rs, profile=_profile(seed=99))
    acc_pair, *_ = grouped_cv(Xp, y, pids, "gbdt")
    assert acc_pair > acc_raw
    assert acc_pair > 0.85, acc_pair


def test_prompt_leakage_guard():
    from sklearn.model_selection import GroupKFold
    rs = make(n_prompts=20, steps=5)
    X, y, pids, _ = feature_matrix(rs)
    for tr, te in GroupKFold(5).split(X, y, pids):
        assert not set(pids[tr]) & set(pids[te])


def test_drift_detects_swap_and_not_reference():
    profile = _profile(seed=99)
    train = make(n_prompts=60, steps=40, seed=0)
    X, y, pids, names = feature_matrix(train, profile=profile)
    m = make_model("gbdt"); m.fit(X, y)
    bundle = {"model": m, "features": names, "labels": sorted(set(y)), "profile": profile}
    test = make(n_prompts=60, steps=40, seed=1)
    ref = [r for r in test if r.condition == "toy/fp16"]
    drift = [r for r in test if r.condition == "toy/nf4"]
    subtle = [r for r in test if r.condition == "toy/int8"]
    ok = detection_curve(bundle, "toy/fp16", ref)
    assert ok["samples_to_detect"] is None, ok["final"]
    bad = detection_curve(bundle, "toy/fp16", drift)
    assert bad["samples_to_detect"] is not None and bad["samples_to_detect"] <= 10, bad["final"]
    sub = detection_curve(bundle, "toy/fp16", subtle)
    assert sub["samples_to_detect"] is not None, sub["final"]
    print("samples_to_detect nf4:", bad["samples_to_detect"], "int8:", sub["samples_to_detect"])
