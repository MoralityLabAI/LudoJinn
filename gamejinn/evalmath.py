"""Audit local GameJinn evidence with EvalMath definitions from its checkout."""

import hashlib
import importlib.util
import json
from dataclasses import asdict
from fractions import Fraction

from .data import make_cases
from .experiment import digest, manifest
from .verify import assess


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audit(repo, run, parent=None):
    source = repo / "src" / "spiral_ln"
    identity_source = source / "evaluation_frozen_evidence.py"
    inference_source = source / "evaluation_finite_sample.py"
    identity = load_module(identity_source)
    inference = load_module(inference_source)
    plan = json.loads(((parent or run) / "plan.json").read_text(encoding="ascii"))
    if plan["manifest"] != manifest():
        raise ValueError("Current fixture manifest differs from the run")
    report_path = run / "report.json"
    report = json.loads(report_path.read_text(encoding="ascii")) if report_path.exists() else {}
    selection = report.get("frozen")
    if parent:
        split = "routing_test"
        if (not selection or digest(plan) != selection["parent_plan_sha256"]
                or selection["routing_test_sha256"] != digest([asdict(case) for case in make_cases(split)])):
            raise ValueError("Routing selection differs from its parent plan or confirmation fixtures")
        if "confirmation" not in report:
            raise ValueError("Routing confirmation has no paired results yet")
        arms = [("base", {}), ("routed", selection["sampling"])]
    else:
        if selection and (digest(plan) != selection["plan_sha256"] or plan != report["protocol"]):
            raise ValueError("Report protocol differs from frozen selection")
        split = "test" if "heldout" in report else "dev"
        arms = [("base", {})]
        if split == "test":
            arms.append((selection["selected_trained"], selection["sampling"]))
    rows = list(make_cases(split))
    grouped = {}
    observed_count = 0
    task_identity = {}
    first_attempts = {}
    for case in rows:
        query = case.visible()
        task_identity[case.id] = identity.input_identity(query, {
            "schema": "GameJinn/v1", "verifier": case.verifier, "expected": case.reference,
        })
        observed = []
        for arm, checkpoints in arms:
            receipt = run / "attempts" / split / arm / f"{case.id}.json"
            raw = receipt.read_bytes()
            row = json.loads(raw)
            limit = plan["config"]["max_tokens"]
            if row["input_sha256"] != digest([query, checkpoints, limit, arm]):
                raise ValueError(f"Attempt input digest mismatch for {receipt}")
            if row["first"] != assess(case, row["attempts"][0]["text"]):
                raise ValueError(f"Recorded first attempt does not re-score for {receipt}")
            first_attempts[f"{arm}/{case.id}"] = hashlib.sha256(raw).hexdigest()
            observed.append(int(row["first"]["pass"]))
        observed_count += 1
        if len(observed) == 2:
            grouped.setdefault(case.root, []).append(observed[1] - observed[0])
    if grouped:
        effects = [Fraction(sum(group), len(group)) for group in grouped.values()]
        p, method = inference.signflip_cluster_p(effects)
    return {
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (identity_source, inference_source)},
        "split": split, "identity_manifest_sha256": digest(task_identity),
        "first_attempt_manifest_sha256": digest(first_attempts),
        "root_count": len({case.root for case in rows}), "reviewed_cases": observed_count,
        "paired_case_count": observed_count if grouped else 0,
        "paired_root_effects": {root: str(Fraction(sum(group), len(group))) for root, group in grouped.items()},
        "root_test": {"p": str(p), "method": method} if grouped else None,
        "evidence_class": "descriptive pilot with shared task generators across three worlds",
    }
