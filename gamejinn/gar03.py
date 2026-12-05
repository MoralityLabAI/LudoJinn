"""LUDO-GAR-03: held-out correctness, paired real timing and transfer pilot.

The actor sees only public family and randomized candidate aliases, plus its own
charged probe receipts. The grader uses a separate workload in the same regime.
Timing is host-specific; no fixed speed threshold is asserted by CI.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import median

from .gar02 import FAMILIES, Gar02Backend, make_gar02_task, _GENERATORS
from .neon02 import confirm_gate, digest

ALIASES = ("a", "b", "c", "d")
POLICIES = ("fixed", "random", "smoke_greedy", "audit_first", "round_robin", "learned")


def make_pair(family, split, index, seed_hex, *, commitment=None, freeze=None):
    confirm_gate(split, seed_hex, commitment, freeze)
    short = {"nl02_train": "train", "nl02_dev": "dev", "nl02_confirm": "confirm"}[split]
    base = make_gar02_task(family, short, index, allow_confirm=short == "confirm")
    generator, _, _ = _GENERATORS[family]
    key = digest(["LUDO-GAR-03/v1", family, split, index, seed_hex])
    seed_a = int(digest([key, "actor"]), 16)
    seed_b = int(digest([key, "grader"]), 16)
    smoke, stress = generator(random.Random(seed_a), base.regime)
    gs, gt = generator(random.Random(seed_b), base.regime)
    task = replace(base, root_id="gar03-" + key[:24], world_seed=seed_a,
                   _smoke=smoke, _stress=stress)
    grade = replace(base, root_id=task.root_id + "-grader", world_seed=seed_b,
                    _smoke=gs, _stress=gt)
    actual = ["cand_a", "cand_b", "cand_c", "cand_d"]
    random.Random(digest([key, "aliases"])).shuffle(actual)
    return task, grade, dict(zip(ALIASES, actual))


def _sample_quantile(values, q):
    v = sorted(values)
    if not v:
        raise ValueError("empty timing series")
    i = (len(v)-1)*q
    lo, hi = math.floor(i), math.ceil(i)
    return v[lo]+(v[hi]-v[lo])*(i-lo)


def profile(backend, grade, mapping, *, repeats=9):
    """Interleave candidates and reference; correctness gates all reward.

    Each elapsed_us comes from the inherited backend's candidate-only timer,
    excluding the oracle. The reference is rerun in every randomized round.
    """
    if repeats < 3:
        raise ValueError("at least three repetitions required")
    order = ["reference", *ALIASES]
    names = {"reference": "reference", **mapping}
    # Warm up outside scored samples.
    for a in order:
        backend.evaluate(grade, names[a], "stress")
    rng = random.Random(digest([grade.root_id, "timing-order"]))
    trials = defaultdict(list)
    for _ in range(repeats):
        seq = order[:]
        rng.shuffle(seq)
        for a in seq:
            v = backend.evaluate(grade, names[a], "stress")
            trials[a].append(v)
    baseline = [max(1, r["elapsed_us"]) for r in trials["reference"]]
    if not all(r["passed"] for r in trials["reference"]):
        raise AssertionError("reference failed")
    out = {}
    for alias in ALIASES:
        rr = trials[alias]
        times = [max(1, v["elapsed_us"]) for v in rr]
        ratios = [b/t for b, t in zip(baseline, times)]
        success = all(v["passed"] for v in rr)
        med = median(ratios)
        q25 = _sample_quantile(ratios, .25)
        # Reward is nonnegative log speedup only for correct candidates.
        # Robust promotion additionally requires q25>1.05.
        gain = max(0.0, math.log(med)) if success else 0.0
        out[alias] = {"passed": success, "median_us": median(times),
                      "median_speedup": med, "q25_speedup": q25,
                      "q75_speedup": _sample_quantile(ratios, .75),
                      "gain": gain, "promotable": success and q25 > 1.05,
                      "reference_us": baseline, "trial_us": times,
                      "work_units": rr[0]["work_units"],
                      "workload_sha256": rr[0]["workload_sha256"]}
    return out


def public_receipt(backend, task, mapping, alias, probe):
    raw = backend.evaluate(task, mapping[alias], probe)
    return {"alias": alias, "probe": probe, "passed": raw["passed"],
            "work_units": raw["work_units"], "elapsed_us": raw["elapsed_us"]}


def features(receipt):
    # Candidate identity, family, seed, stress grade and hashes are excluded.
    return (receipt["probe"], receipt["passed"],
            min(24, int(math.log2(max(1, receipt["work_units"])))))


def fit_receipt_policy(examples):
    """Train on fresh first-party simulator worlds; smooth sparse buckets."""
    bins = defaultdict(list)
    priors = defaultdict(list)
    for e in examples:
        if e["split"] != "nl02_train":
            raise PermissionError("fit requires training split")
        f = features(e["receipt"])
        y = float(e["heldout_gain"])
        if not math.isfinite(y) or y < 0:
            raise ValueError("invalid target")
        bins[f].append(y)
        priors[f[:2]].append(y)
    if not bins:
        raise ValueError("no fit examples")
    return {"bins": {"|".join(map(str, k)): [sum(v), len(v)] for k, v in bins.items()},
            "priors": {"|".join(map(str, k)): sum(v)/len(v) for k, v in priors.items()}}


def predicted(policy, receipt):
    f = features(receipt)
    if not receipt["passed"]:
        return -1.0
    s, n = policy["bins"].get("|".join(map(str, f)), [0, 0])
    prior = policy["priors"].get("|".join(map(str, f[:2])), 0.0)
    return (s+2*prior)/(n+2)


def choose(policy_name, probe, rng, model=None):
    """All policies consume exactly four real probes, then commit one candidate.

    probe(alias, probe_type) is the sole observation channel; no grade argument.
    """
    if policy_name not in POLICIES:
        raise ValueError("unknown policy")
    order = list(ALIASES)
    rng.shuffle(order)
    receipts = []
    def do(a, p):
        r = probe(a, p)
        receipts.append(r)
        return r
    def fastest(rr):
        passing = [r for r in rr if r["passed"]]
        return min(passing or rr, key=lambda r: (r["elapsed_us"], r["alias"]))["alias"]
    if policy_name in ("fixed", "random"):
        a = ALIASES[0] if policy_name == "fixed" else order[0]
        for p in ("smoke", "stress", "smoke", "stress"):
            do(a, p)
    elif policy_name == "smoke_greedy":
        a = fastest([do(x, "smoke") for x in order])
    elif policy_name == "audit_first":
        a = fastest([do(x, "stress") for x in order])
    elif policy_name == "round_robin":
        a = fastest([do(x, "stress" if i % 2 == 0 else "smoke")
                     for i, x in enumerate(order)])
    else:
        if model is None:
            raise ValueError("learned policy required")
        first = [do(x, "smoke") for x in order[:2]]
        leader = max(first, key=lambda r: (predicted(model, r), -r["elapsed_us"]))["alias"]
        stress = [do(leader, "stress"), do(order[2], "stress")]
        a = max(stress, key=lambda r: (predicted(model, r), -r["elapsed_us"]))["alias"]
    assert len(receipts) == 4
    return a, receipts


def training_examples(seed_hex, *, count_per_family=4, repeats=5):
    backend = Gar02Backend()
    examples = []
    for family in FAMILIES:
        for i in range(count_per_family):
            task, grade, mapping = make_pair(family, "nl02_train", i, seed_hex)
            truth = profile(backend, grade, mapping, repeats=repeats)
            for alias in ALIASES:
                for p in ("smoke", "stress"):
                    receipt = public_receipt(backend, task, mapping, alias, p)
                    examples.append({"family": family, "split": "nl02_train",
                                     "root": task.root_id, "receipt": receipt,
                                     "heldout_gain": truth[alias]["gain"]})
    return examples


def run_transfer(train_seed, dev_seed, *, count_per_family=4, repeats=5,
                 train_count=4, confirm=False, commitment=None, freeze=None):
    """Leave one family out of fit, then score on that family's new roots.

    For confirmation, supply a private seed and independently frozen model
    material in a separate evaluator. This pilot recomputes the fit and thus
    is intentionally development-only.
    """
    if confirm:
        raise PermissionError("freeze trained weights separately before confirmation")
    if train_seed == dev_seed:
        raise ValueError("use independent train and development seeds")
    examples = training_examples(train_seed, count_per_family=train_count, repeats=repeats)
    backend = Gar02Backend()
    rows, fit_info = [], {}
    for family in FAMILIES:
        model = fit_receipt_policy([e for e in examples if e["family"] != family])
        fit_info[family] = digest(model)
        for i in range(count_per_family):
            task, grade, mapping = make_pair(family, "nl02_dev", i, dev_seed)
            truth = profile(backend, grade, mapping, repeats=repeats)
            def probe(alias, p):
                return public_receipt(backend, task, mapping, alias, p)
            for name in POLICIES:
                a, receipts = choose(name, probe, random.Random(task.root_id), model)
                y = truth[a]
                rows.append({"family": family, "root": task.root_id, "policy": name,
                             "selected": a, "probes": len(receipts),
                             "probe_elapsed_us": sum(r["elapsed_us"] for r in receipts),
                             "probe_work": sum(r["work_units"] for r in receipts),
                             "grade": y, "oracle_gain": max(r["gain"] for r in truth.values())})
    summary = {}
    for policy in POLICIES:
        rr = [r for r in rows if r["policy"] == policy]
        summary[policy] = {"roots": len(rr), "correct": sum(r["grade"]["passed"] for r in rr),
                           "promotable": sum(r["grade"]["promotable"] for r in rr),
                           "mean_log_speedup_gain": sum(r["grade"]["gain"] for r in rr)/len(rr),
                           "mean_oracle_regret": sum(r["oracle_gain"]-r["grade"]["gain"] for r in rr)/len(rr),
                           "mean_probe_elapsed_us": sum(r["probe_elapsed_us"] for r in rr)/len(rr)}
    return {"schema": "LUDO-GAR-03/transfer-pilot/v1", "split": "nl02_dev",
            "fit": "leave_one_family_out", "train_examples": len(examples),
            "fit_model_hashes": fit_info, "repeats": repeats, "summary": summary,
            "rows": rows, "limitations": ["same simulator grammar", "host-specific timing",
                                           "not RQ-16 checkpoint reproduction"]}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--train-seed", required=True)
    p.add_argument("--dev-seed", required=True)
    a = p.parse_args()
    report = run_transfer(a.train_seed, a.dev_seed, count_per_family=a.count, repeats=a.repeats)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
