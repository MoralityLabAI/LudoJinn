"""Select LoRA routes from development results, then compare them on fresh worlds."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from .control import ControlMesh, RecursiveRouter
from .data import TRACKS, make_cases
from .experiment import compare, digest, evaluate, paired_roots, store
from .tinker_backend import TinkerBackend


def select_tracks(report):
    gate = report["protocol"]["gate"]
    incumbent = report["base_dev"]["first"]["by_competency"]
    choices, sampling = {}, {}
    for track in sorted(set(TRACKS.values())):
        competencies = [skill for skill, owner in TRACKS.items() if owner == track]
        choices[track] = {"arm": "base", "macro_delta": 0}
        for candidate in report["candidates"]:
            scores = candidate["dev"]["first"]["by_competency"]
            gains = {skill: scores[skill] - incumbent[skill] for skill in competencies}
            delta = mean(gains.values())
            if (min(gains.values()) >= -gate["max_drop"] and delta >= gate["min_gain"]
                    and delta > choices[track]["macro_delta"]):
                choices[track] = {"arm": candidate["arm"], "macro_delta": delta, "by_skill_delta": gains}
                sampling[track] = candidate["sampling"][track]
    return choices, sampling


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--key-file")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    report = json.loads((args.run / "report.json").read_text(encoding="ascii"))
    protocol = report["protocol"]
    gate, config = protocol["gate"], protocol["config"]
    choices, sampling = select_tracks(report)
    if not sampling:
        parser.error("No specialist cleared the development gate")
    frozen = {
        "protocol": "GameJinn track selection v1",
        "parent_plan_sha256": digest(protocol),
        "choices": choices, "sampling": sampling, "gate": gate,
        "routing_test_sha256": digest([asdict(item) for item in make_cases("routing_test")]),
    }
    selection_path = args.out / "selection.json"
    if selection_path.exists() and json.loads(selection_path.read_text(encoding="ascii")) != frozen:
        raise ValueError("Existing routing selection differs")
    store(selection_path, frozen)
    backend = TinkerBackend(args.key_file, effort=config["effort"], renderer=config.get("renderer", "tml"))
    mesh = ControlMesh(RecursiveRouter.load(args.run / "router.npz"))
    options = {"workers": args.workers, "token_limit": config["max_tokens"]}
    development, _ = evaluate(backend, mesh, args.out, "dev", "routed", sampling, **options)
    dev_gate = compare(development, report["base_dev"], **gate)
    result = {"frozen": frozen, "dev": development, "dev_decision": dev_gate}
    if dev_gate["promote"]:
        base, base_rows = evaluate(backend, mesh, args.out, "routing_test", "base", {}, **options)
        routed, routed_rows = evaluate(backend, mesh, args.out, "routing_test", "routed", sampling, **options)
        decision = compare(routed, base, **gate)
        result["confirmation"] = {"base": base, "routed": routed, "decision": decision,
                                  "paired_roots": paired_roots(base_rows, routed_rows)}
        result["deployment"] = {"sampling": sampling if decision["promote"] else {},
                                "status": "routed" if decision["promote"] else "base"}
    else:
        result["deployment"] = {"sampling": {}, "status": "base"}
    store(args.out / "report.json", result)


if __name__ == "__main__":
    main()
