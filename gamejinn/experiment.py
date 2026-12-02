"""Run bounded SFT, paired development selection, and an optional locked readout."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from random import Random
from statistics import mean

from . import BASE_MODEL
from .control import SKILLS, ControlMesh, RecursiveRouter, prompt
from .data import TRACKS, make_cases
from .tinker_backend import CheckpointStorageFull, TinkerBackend
from .verify import assess


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("ascii")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def store(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(canonical(value))
    tmp.replace(path)


def manifest():
    return {
        split: {
            "roots": sorted({case.root for case in cases}),
            "cases": len(cases),
            "sha256": digest([asdict(case) for case in cases]),
        }
        for split in ("train", "dev", "test")
        for cases in [list(make_cases(split))]
    }


def summarize(rows, stage):
    domains = {}
    for competency in TRACKS:
        selected = [r for r in rows if r["competency"] == competency]
        domains[competency] = mean(r[stage]["pass"] for r in selected)
    return {
        "macro_pass": mean(domains.values()),
        "by_competency": domains,
        "strict_passes": sum(r[stage]["pass"] for r in rows),
        "case_count": len(rows),
        "root_count": len({r["root"] for r in rows}),
    }


def evaluate(backend, mesh, output, split, arm, checkpoints, *, workers, token_limit):
    cases = list(make_cases(split))

    def evaluate_case(case):
        path = output / "attempts" / split / arm / f"{case.id}.json"
        identity = digest([case.visible(), checkpoints, token_limit, arm])
        if path.exists():
            row = json.loads(path.read_text(encoding="ascii"))
            if row["input_sha256"] != identity:
                raise ValueError(f"Existing attempt uses different inputs: {path}")
            return row
        result = mesh.run(case.visible(), backend, checkpoints, token_limit)
        evaluations = [assess(case, attempt["text"]) for attempt in result["attempts"]]
        row = {
            "id": case.id, "root": case.root, "competency": case.competency,
            "input_sha256": identity, "first": evaluations[0], "final": evaluations[-1], **result,
        }
        store(path, row)
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(evaluate_case, cases))
    result = {
        "first": summarize(rows, "first"), "final": summarize(rows, "final"),
        "route_correct": sum(r["route"] == r["competency"] for r in rows),
        "generated_tokens": sum(a["generated_tokens"] for r in rows for a in r["attempts"]),
        "model_calls": sum(len(r["attempts"]) for r in rows),
    }
    store(output / f"{split}-{arm}.json", result)
    print(f"{split}/{arm}: {result['first']['strict_passes']}/{len(rows)} first attempts", flush=True)
    return result, rows


def training_rows(cases, track, count, seed, previous=None):
    rng = Random(seed)
    groups = {}
    for case in cases:
        if TRACKS[case.competency] == track:
            groups.setdefault(case.verifier, []).append(case)
    for group in groups.values():
        rng.shuffle(group)
    order = sorted(groups)
    if previous is not None:
        order.sort(key=lambda kind: previous[groups[kind][0].competency])
    regime = order if previous is None else order[:max(1, len(order) // 2)] + order
    chosen = []
    target = min(count, sum(map(len, groups.values())))
    while len(chosen) < target:
        for kind in regime:
            if groups[kind] and len(chosen) < target:
                chosen.append(groups[kind].pop())
    rng.shuffle(chosen)
    return [(prompt(c.visible(), c.competency), c.reference) for c in chosen]


def compare(arm, incumbent, *, min_gain, max_drop):
    candidate, reference = arm["first"], incumbent["first"]
    gains = {key: candidate["by_competency"][key] - value
             for key, value in reference["by_competency"].items()}
    gain = candidate["macro_pass"] - reference["macro_pass"]
    return {"macro_delta": gain, "competency_delta": gains,
            "promote": gain >= min_gain and min(gains.values()) >= -max_drop}


def paired_roots(reference, candidate):
    previous = {row["id"]: row for row in reference}
    return {
        root: {
            "cases": len(cases),
            "wins": sum(row["first"]["pass"] and not previous[row["id"]]["first"]["pass"] for row in cases),
            "losses": sum(previous[row["id"]]["first"]["pass"] and not row["first"]["pass"] for row in cases),
        }
        for root in sorted({row["root"] for row in candidate})
        for cases in [[row for row in candidate if row["root"] == root]]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--key-file")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--examples-per-adapter", type=int, default=24)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--effort", type=float, default=0.2)
    parser.add_argument("--renderer", choices=("tml", "hf"), default="tml")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if min(args.rounds, args.rank, args.examples_per_adapter, args.batch_size, args.workers) < 1 or args.max_tokens < 2:
        parser.error("Round, adapter, batch and worker counts must be positive and token limit at least two")
    if not 0 <= args.effort < 1 or not 0 < args.learning_rate < 1:
        parser.error("Effort must be in [0, 1) and learning rate must be in (0, 1)")
    if args.baseline_only and args.confirm:
        parser.error("Held-out evaluation requires training and a frozen selection")
    out = args.out
    if out.exists() and not out.is_dir():
        parser.error("--out must name a directory")
    gate = {"min_gain": 0.02, "max_drop": 0.34}
    plan = {"model": BASE_MODEL, "gate": gate, "manifest": manifest(), "seed": 42,
            "skills": {p.parent.name: digest(p.read_text(encoding="utf-8")) for p in sorted(SKILLS.glob("*/SKILL.md"))},
            "protocol": "v1:first-attempt macro competency pass; two calls; heldout after freeze",
            "config": {k: v for k, v in vars(args).items()
                       if k not in {"out", "key_file", "workers", "confirm", "baseline_only", "renderer"}}}
    if args.renderer != "tml":
        plan["config"]["renderer"] = args.renderer
    prereg = out / "plan.json"
    if prereg.exists() and json.loads(prereg.read_text(encoding="ascii")) != plan:
        parser.error("Existing run has a different plan. Choose a new --out directory.")
    store(prereg, plan)
    backend = TinkerBackend(args.key_file, effort=args.effort, renderer=args.renderer)
    train = list(make_cases("train"))
    router = RecursiveRouter.fit(train)
    router.save(out / "router.npz")
    mesh = ControlMesh(router)
    eval_args = {"workers": args.workers, "token_limit": args.max_tokens}
    baseline, baseline_rows = evaluate(backend, mesh, out, "dev", "base", {}, **eval_args)
    if args.baseline_only:
        return
    incumbent, incumbent_name = baseline, "base"
    previous, parent = None, {}
    candidates = []
    for step in range(1, args.rounds + 1):
        arm = f"round-{step}"
        print(f"Training {arm}", flush=True)

        def train_track(track):
            path = out / "checkpoints" / arm / f"{track}.json"
            if path.exists():
                return track, json.loads(path.read_text(encoding="ascii"))
            kwargs = {"rank": args.rank, "learning_rate": args.learning_rate / (1 + (step - 1) / 2),
                      "batch_size": args.batch_size, "seed": 42 + step, "name": f"gamejinn-{track}-{step}",
                      "parent": parent.get(track, {}).get("training")}
            rows = training_rows(train, track, args.examples_per_adapter, 42 + step, previous)
            checkpoint = backend.train(rows, **kwargs)
            store(path, checkpoint)
            print(f"{arm}/{track}: saved training and sampler checkpoints", flush=True)
            return track, checkpoint

        try:
            with ThreadPoolExecutor(max_workers=3) as pool:
                checkpoints = dict(pool.map(train_track, sorted(set(TRACKS.values()))))
        except CheckpointStorageFull as error:
            parser.exit(2, f"{error} Resume with the same --out directory.\n")
        sampling = {track: paths["sampling"] for track, paths in checkpoints.items()}
        summary, rows = evaluate(backend, mesh, out, "dev", arm, sampling, **eval_args)
        decision = compare(summary, incumbent, **gate)
        if decision["promote"]:
            incumbent, incumbent_name = summary, arm
            parent = checkpoints
        previous = summary["first"]["by_competency"]
        candidates.append({"arm": arm, "sampling": sampling, "dev": summary, "decision": decision,
                           "paired_roots_vs_base": paired_roots(baseline_rows, rows)})
    selected = next((c for c in candidates if c["arm"] == incumbent_name),
                    max(candidates, key=lambda candidate: candidate["dev"]["first"]["macro_pass"]))
    frozen = {"promoted_dev": incumbent_name, "selected_trained": selected["arm"],
              "sampling": selected["sampling"], "plan_sha256": digest(plan)}
    lock = out / "selection.json"
    if lock.exists() and json.loads(lock.read_text(encoding="ascii")) != frozen:
        raise ValueError("Frozen selection mismatch")
    store(lock, frozen)
    report = {"protocol": plan, "base_dev": baseline, "candidates": candidates, "frozen": frozen}
    report_path = out / "report.json"
    if report_path.exists():
        existing = json.loads(report_path.read_text(encoding="ascii"))
        if existing.get("frozen") != frozen:
            raise ValueError("Existing report differs from frozen selection")
        if "heldout" in existing:
            report["heldout"] = existing["heldout"]
    store(report_path, report)
    if args.confirm:
        base_test, base_rows = evaluate(backend, mesh, out, "test", "base", {}, **eval_args)
        trained_test, trained_rows = evaluate(backend, mesh, out, "test", selected["arm"],
                                             selected["sampling"], **eval_args)
        report["heldout"] = {"base": base_test, "trained": trained_test,
                             "decision": compare(trained_test, base_test, **gate),
                             "paired_roots": paired_roots(base_rows, trained_rows)}
        store(report_path, report)


if __name__ == "__main__":
    main()
