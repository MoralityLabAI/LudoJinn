"""Inspect, route, and score GameJinn tasks from the command line."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .allocation_trial import load_policy
from .control import MIN_SKILL_CONFIDENCE, ControlMesh, RecursiveRouter
from .data import TRACKS, make_cases
from .evalmath import audit
from .experiment import digest, manifest
from .storyworld import export_case, verify_and_convert
from .tinker_backend import TinkerBackend
from .verify import assess


def load_router(path):
    return RecursiveRouter.load(path) if path else RecursiveRouter.fit(list(make_cases("train")))


def main():
    parser = argparse.ArgumentParser(prog="gamejinn")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("manifest")
    dataset = commands.add_parser("dataset")
    dataset.add_argument("split", choices=("train", "dev", "test", "routing_test"))
    dataset.add_argument("--references", action="store_true")
    route = commands.add_parser("route")
    route.add_argument("brief")
    route.add_argument("--router", type=Path)
    generate = commands.add_parser("generate")
    generate.add_argument("request", type=Path, help="JSON with brief, inputs and output_fields")
    generate.add_argument("--run", type=Path, help="Experiment directory with the frozen selection")
    deployment = generate.add_mutually_exclusive_group()
    deployment.add_argument("--routing-run", type=Path, help="Use the guarded routing experiment deployment")
    deployment.add_argument("--allocation-run", type=Path, help="Use the TRM trained on saved paired rollouts")
    deployment.add_argument("--candidate", action="store_true", help="Use the selected trained bundle as an exploratory run")
    generate.add_argument("--key-file", type=Path)
    generate.add_argument("--renderer", choices=("tml", "hf"), default="tml")
    generate.add_argument("--max-tokens", type=int, default=1200)
    grade = commands.add_parser("grade")
    grade.add_argument("split", choices=("train", "dev", "test", "routing_test"))
    grade.add_argument("artifact", type=Path, help="JSON map of case IDs to submitted objects")
    sweep = commands.add_parser("sweepweave")
    sweep.add_argument("case_id", help="Training encounter case ID")
    sweep.add_argument("out", type=Path)
    sweep.add_argument("--artifact", type=Path, help="Use an encounter artifact in place of the training example")
    sweep.add_argument("--gptstoryworld", type=Path)
    run_audit = commands.add_parser("audit")
    run_audit.add_argument("run", type=Path)
    run_audit.add_argument("--evalmath", type=Path, required=True)
    run_audit.add_argument("--parent-run", type=Path, help="Parent pilot directory for a routing confirmation")
    args = parser.parse_args()
    if args.command == "manifest":
        result = manifest()
    elif args.command == "dataset":
        for case in make_cases(args.split):
            row = asdict(case) if args.references else {"id": case.id, **case.visible()}
            print(json.dumps(row, ensure_ascii=True))
        return
    elif args.command == "route":
        router = load_router(args.router)
        passes = router.route({"brief": args.brief, "output_fields": {}})
        skill = max(passes[-1], key=passes[-1].get)
        result = {"skill": skill, "confidence": passes[-1][skill],
                  "track": TRACKS[skill] if passes[-1][skill] >= MIN_SKILL_CONFIDENCE else None, "passes": passes}
    elif args.command == "generate":
        if not args.run and (args.routing_run or args.allocation_run or args.candidate):
            parser.error("A deployment option requires --run")
        request = json.loads(args.request.read_text(encoding="utf-8"))
        if not (type(request) is dict and set(request) == {"brief", "inputs", "output_fields"}
                and type(request["brief"]) is str and type(request["inputs"]) is dict
                and type(request["output_fields"]) is dict and request["output_fields"]):
            parser.error("Provide a brief string, an inputs object and a nonempty output_fields object")
        checkpoints = {}
        effort = 0.2
        router_path = None
        allocator = None
        renderer = args.renderer
        if args.run:
            router_path = args.run / "router.npz"
            plan = json.loads((args.run / "plan.json").read_text(encoding="ascii"))
            effort = plan["config"]["effort"]
            renderer = plan["config"].get("renderer", "tml")
            selection = json.loads((args.run / "selection.json").read_text(encoding="ascii"))
            if args.candidate or selection["promoted_dev"] != "base":
                checkpoints = selection["sampling"]
            if args.allocation_run:
                allocator = load_policy(args.allocation_run, plan, selection, router_path)
                checkpoints = selection["sampling"]
            if args.routing_run:
                routing = json.loads((args.routing_run / "report.json").read_text(encoding="ascii"))
                frozen = json.loads((args.routing_run / "selection.json").read_text(encoding="ascii"))
                if routing["frozen"] != frozen or frozen["parent_plan_sha256"] != digest(plan):
                    raise ValueError("Routing report does not match the frozen parent trial")
                confirmed = routing.get("confirmation", {}).get("decision", {}).get("promote")
                checkpoints = frozen["sampling"] if confirmed and routing["dev_decision"]["promote"] else {}
        backend = TinkerBackend(args.key_file, effort=effort, renderer=renderer)
        result = ControlMesh(load_router(router_path), allocator=allocator).run(
            request, backend, checkpoints, args.max_tokens,
        )
    elif args.command == "grade":
        cases = list(make_cases(args.split))
        entries = json.loads(args.artifact.read_text(encoding="utf-8"))
        if type(entries) is not dict or set(entries) - {case.id for case in cases}:
            parser.error("Submission must map valid case IDs to submitted objects")
        result = {case.id: assess(case, json.dumps(entries.get(case.id))) for case in cases}
    elif args.command == "sweepweave":
        case = next((c for c in make_cases("train") if c.id == args.case_id and c.verifier == "encounter"), None)
        if case is None:
            parser.error("Supply a training encounter ID")
        output = json.loads(args.artifact.read_text(encoding="utf-8")) if args.artifact else case.reference
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(export_case(case, output), indent=2) + "\n", encoding="utf-8")
        result = {"world": str(args.out)}
        if args.gptstoryworld:
            result.update(verify_and_convert(args.gptstoryworld, args.out))
    else:
        result = audit(args.evalmath, args.run, parent=args.parent_run)
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
