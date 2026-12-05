"""NEON-LUDO-02: prospective splits, audit, paired metrics and notebook certificates.

No model API calls. This module does not grant training rights or access to a
confirmation seed. Keep the seed outside the checkout and publish only its hash
until the evaluation policy, checkpoints and configuration are frozen.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import random
import re

from .data import ROOTS, world_cases
from .neon_splits import NEON_ROOTS

PARENT = "5f5a8138752aad979452aa91150ceecae6fbe70c"
HISTORICAL = frozenset({"dev", "test", "routing_test", "neon_dev", "neon_confirm", "confirm"})
SIZES = {"nl02_train": 32, "nl02_dev": 12, "nl02_confirm": 24}
SEED_DOMAIN = "NEON-LUDO-02/v1"


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def seed_commitment(seed_hex):
    if not isinstance(seed_hex, str) or not re.fullmatch(r"[0-9a-f]{64}", seed_hex):
        raise ValueError("a private 256-bit lower-case hex seed is required")
    return sha256(bytes.fromhex(seed_hex)).hexdigest()


def confirm_gate(split, seed_hex, commitment=None, freeze=None):
    if split not in SIZES:
        raise ValueError("unknown prospective split")
    actual = seed_commitment(seed_hex)
    if split == "nl02_confirm":
        if commitment != actual or not isinstance(freeze, dict):
            raise PermissionError("confirmation requires matching seed commitment and freeze manifest")
        for key in ("policy_sha256", "checkpoint_sha256", "config_sha256", "train_manifest_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", str(freeze.get(key, ""))):
                raise PermissionError("freeze missing " + key)
        if freeze.get("confirm_seed_commitment") != commitment:
            raise PermissionError("freeze does not bind the confirmation seed")
    return actual


def fresh_cases(split, seed_hex, *, commitment=None, freeze=None, count=None):
    """New root identities and numerical fixtures; same inherited task grammar.

    Gate checks commitments, not the truth or timing of freeze assertions.
    External custody and timestamped freeze are required for prospective claims.
    """
    confirm_gate(split, seed_hex, commitment, freeze)
    n = SIZES[split] if count is None else count
    if type(n) is not int or not 1 <= n <= SIZES[split]:
        raise ValueError("invalid root count")
    old = {w[0] for worlds in (*ROOTS.values(), *NEON_ROOTS.values()) for w in worlds}
    occupations = [
        ("canal surveyor", "water level rod", "canal crews", "lock inspectors", "rising sediment"),
        ("seed archivist", "seed drawer", "orchard workers", "garden wardens", "soil salinity"),
        ("bell founder", "casting mold", "metal workers", "market elders", "copper shortages"),
        ("weather recorder", "rain gauge", "shepherds", "route keepers", "unseasonal hail"),
        ("bridge painter", "paint scraper", "ferry hands", "bridge inspectors", "salt corrosion"),
        ("pottery trader", "glaze sample", "clay diggers", "trade stewards", "kiln repairs"),
        ("map printer", "printing block", "trail guides", "map guild", "landslides"),
        ("grain inspector", "weighing pan", "farmers", "warehouse clerks", "grain spoilage"),
    ]
    for i in range(n):
        key = digest([SEED_DOMAIN, split, seed_hex, i])
        town = "Ludo" + key[:12]
        if town in old:
            raise AssertionError("root collision")
        old.add(town)
        rng = random.Random(key)
        trade, prop, residents, officials, pressure = rng.choice(occupations)
        world = (town, "N" + key[12:20], trade, prop, residents, officials, pressure)
        yield from world_cases(split, 0, world)


def case_manifest(cases):
    cases = list(cases)
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case IDs")
    return {"roots": sorted({c.root for c in cases}), "cases": len(cases),
            "sha256": digest([asdict(c) for c in cases])}


def native_training_examples(seed_hex):
    """First-party procedural references; no prior model-generated text."""
    from .verify import assess
    for c in fresh_cases("nl02_train", seed_hex):
        answer = json.dumps(c.reference, sort_keys=True)
        verdict = assess(c, answer)
        if not verdict["pass"]:
            raise AssertionError("reference failed: " + c.id)
        yield {"case_id": c.id, "root": c.root, "split": c.split,
               "competency": c.competency, "visible": c.visible(), "answer": answer,
               "verifier": verdict, "provenance": "first_party_procedural_reference",
               "source_revision": PARENT,
               "record_sha256": digest([c.id, c.visible(), answer])}


def audit_handoff(directory):
    """Read actual bytes; report discrepancies; never upgrade permission."""
    p = Path(directory)
    handoff = json.loads((p / "data_corpus_handoff.json").read_text(encoding="utf-8"))
    manifest = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
    problems, rows, seen, content_seen = [], [], set(), set()
    lanes = handoff["released_lanes"]
    split_counts, quarantined = defaultdict(int), []
    integrity = {"record_digest_mismatches": 0, "content_digest_mismatches": 0}
    eval_path = p.parent / "neon-ludo-01-manifests/rq12_hard_long_context.json"
    if eval_path.is_file():
        rq12_ids = {row["task_id"] for row in json.loads(eval_path.read_text(encoding="utf-8"))["rows"]}
    else:
        rq12_ids = set()
        problems.append("RQ-12 evaluation manifest missing")
    rq12_matches = []
    if set(lanes) != set(manifest["lanes"]):
        problems.append("lane sets disagree")
    if set(lanes) != {f.stem for f in p.glob("*.jsonl")}:
        problems.append("file lane sets disagree")
    for lane, expected in sorted(lanes.items()):
        if not re.fullmatch(r"[a-z_]+", lane):
            problems.append("invalid lane name")
            continue
        raw = (p / (lane + ".jsonl")).read_bytes()
        checksum = sha256(raw).hexdigest()
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]
        m = manifest["lanes"].get(lane, {})
        if checksum != expected["sha256"] or checksum != m.get("sha256"):
            problems.append(lane + ": file hash disagreement")
        if len(records) != expected["records"] or len(records) != m.get("records"):
            problems.append(lane + ": record count disagreement")
        if len(raw) != m.get("bytes"):
            problems.append(lane + ": byte count disagreement")
        for row in records:
            k, h = row.get("record_sha256"), row.get("content_sha256")
            split_counts[str(row.get("split"))] += 1
            record_valid = digest({a:b for a,b in row.items() if a != "record_sha256"}) == k
            content_valid = digest({"lane": lane, "root": row.get("independent_root"),
                                    "content": row.get("content")}) == h
            integrity["record_digest_mismatches"] += int(not record_valid)
            integrity["content_digest_mismatches"] += int(not content_valid)
            task_id = (row.get("content") or {}).get("task_id")
            identity = {"lane": lane, "record_sha256": k, "split": row.get("split"),
                        "root": row.get("independent_root"), "task_id": task_id}
            if lane == "long_context_lab_notebooks" and task_id in rq12_ids:
                rq12_matches.append(identity)
            if row.get("split") != "train" or row.get("training_eligible") is not True:
                quarantined.append(identity)
            if not re.fullmatch(r"[0-9a-f]{64}", str(k)) or not re.fullmatch(r"[0-9a-f]{64}", str(h)):
                problems.append(lane + ": missing or invalid digest")
            if k in seen or h in content_seen:
                problems.append(lane + ": duplicate record/content digest")
            seen.add(k)
            content_seen.add(h)
            if row.get("split") != "train" or row.get("training_eligible") is not True:
                problems.append(lane + ": ineligible training row")
            if row.get("contamination_checked") is not True or row.get("lane") != lane:
                problems.append(lane + ": provenance mismatch")
        rows.append({"lane": lane, "records": len(records), "bytes": len(raw), "sha256": checksum})
    total = sum(row["records"] for row in rows)
    if total != handoff["total_training_records"] or total != manifest["total_training_records"]:
        problems.append("total record count disagreement")
    if handoff.get("evaluation_item_count") != manifest.get("quarantined_eval_records"):
        problems.append("quarantine count disagreement between manifests")
    if handoff.get("evaluation_items_exported_to_training") is not False:
        problems.append("evaluation export status invalid")
    return {"lanes": rows, "records": total, "problems": problems,
            "quarantined_eval_records": manifest.get("quarantined_eval_records"),
            "published_report_quarantine_count": 443,
            "larger_model_training_permitted": handoff.get("larger_model_training_permitted") is True,
            "requires_independent_rights_review": True,
            "admission_status": "blocked_pending_reconstruction_and_rights_review",
            "split_counts": dict(split_counts), "integrity": integrity,
            "unapproved_split_quarantine": quarantined,
            "rq12_eval_task_id_overlaps": rq12_matches}


def score(rows):
    """Strict micro and equal-competency macro, with explicit denominators."""
    rows = list(rows)
    if not rows or len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate case score")
    by_skill, by_root = defaultdict(list), defaultdict(list)
    for r in rows:
        if type(r["passed"]) is not bool:
            raise ValueError("strict pass must be boolean")
        by_skill[r["competency"]].append(int(r["passed"]))
        by_root[r["root"]].append(int(r["passed"]))
    skill = {k: {"passed": sum(v), "n": len(v), "accuracy": sum(v)/len(v)}
             for k, v in sorted(by_skill.items())}
    return {"passed": sum(r["passed"] for r in rows), "n": len(rows),
            "micro": sum(r["passed"] for r in rows)/len(rows),
            "macro": sum(x["accuracy"] for x in skill.values())/len(skill),
            "roots": len(by_root), "by_skill": skill}


def paired_cluster_test(a, b, *, draws=20000, seed=42):
    """Two-sided world sign flip; exact for <=16, Monte Carlo otherwise."""
    a, b = list(a), list(b)
    aa, bb = ({r["case_id"]: r for r in arm} for arm in (a, b))
    if not aa or len(aa) != len(a) or len(bb) != len(b) or aa.keys() != bb.keys():
        raise ValueError("matched unique case coverage required")
    by_root = defaultdict(list)
    for k in sorted(aa):
        x, y = aa[k], bb[k]
        if (x["root"], x["competency"]) != (y["root"], y["competency"]):
            raise ValueError("case metadata mismatch")
        if type(x["passed"]) is not bool or type(y["passed"]) is not bool:
            raise ValueError("strict pass must be boolean")
        by_root[x["root"]].append(int(x["passed"]) - int(y["passed"]))
    ds = [Fraction(sum(v), len(v)) for v in by_root.values()]
    n = len(ds)
    obs = abs(sum(ds))
    # Common integer denominator avoids Fraction arithmetic for each draw.
    den = math.lcm(*(d.denominator for d in ds))
    ints = [int(d*den) for d in ds]
    target = abs(sum(ints))
    if n <= 16:
        k = sum(abs(sum(s*d for s, d in zip(signs, ints))) >= target
                for signs in product((-1, 1), repeat=n))
        p = k/(2**n)
        method = "exact"
    else:
        if draws < 1:
            raise ValueError("positive Monte Carlo draw count required")
        rng = random.Random(seed)
        k = sum(abs(sum(rng.choice((-1, 1))*d for d in ints)) >= target
                for _ in range(draws))
        p = (k+1)/(draws+1)
        method = "monte_carlo_plus_one"
    return {"roots": n, "mean_root_effect": float(sum(ds)/n), "p": p,
            "method": method, "draws": 2**n if n <= 16 else draws,
            "case_count": len(aa)}


def fit_router(rows, *, api_penalty=0.0):
    """Small train-only categorical baseline, using paired verified outcomes.

    Rows are independent paired first-pass results on explicitly permitted
    training tasks. No task IDs, answer text or oracle results at inference.
    """
    if api_penalty < 0:
        raise ValueError("negative API penalty")
    stats = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        if r["split"] != "nl02_train" or r.get("permitted_for_target") is not True:
            raise PermissionError("unapproved/nontraining pair")
        if type(r["local_pass"]) is not bool or type(r["api_pass"]) is not bool:
            raise ValueError("paired strict boolean labels required")
        s = stats[r["competency"]]
        s[0] += int(r["api_pass"]) - int(r["local_pass"])
        s[1] += 1
        s[2] += int(r["api_pass"])
    if not stats:
        raise ValueError("no training pairs")
    # Shrink toward zero benefit (two pseudo-observations).
    return {"api_penalty": api_penalty, "benefit": {k: v[0]/(v[1]+2)
             for k, v in sorted(stats.items())}}


def route_batch(policy, visible, *, api_budget):
    """Budgeted selective routing by estimated incremental success."""
    items = list(visible)
    if not 0 <= api_budget <= len(items):
        raise ValueError("invalid API budget")
    ranks = sorted(range(len(items)), key=lambda i:
                   (-policy["benefit"].get(items[i]["competency"], 0), i))
    take = {i for i in ranks[:api_budget]
            if policy["benefit"].get(items[i]["competency"], 0) > policy["api_penalty"]}
    return ["api" if i in take else "local" for i in range(len(items))]


def notebook(seed, *, depth=4, distractors=40):
    """Immutable revision references with later superseding heads."""
    if depth < 1 or distractors < 0:
        raise ValueError("invalid notebook size")
    rng = random.Random(seed)
    events = [{"id": "r0", "key": "base", "value": rng.randrange(1, 1000)}]
    for i in range(1, depth+1):
        events.append({"id": f"r{i}", "key": f"link{i}", "ref": f"r{i-1}",
                       "delta": rng.randrange(-20, 21)})
    for i in range(distractors):
        events.append({"id": f"d{i}", "key": f"noise{i%7}", "value": rng.randrange(1000)})
    events.append({"id": "override", "key": "base", "value": rng.randrange(1001, 2000)})
    return events, f"link{depth}"


def _revision_index(events):
    by_id, heads = {}, {}
    for event in events:
        if event["id"] in by_id:
            raise ValueError("duplicate revision ID")
        if "ref" in event and event["ref"] not in by_id:
            raise ValueError("forward or dangling reference")
        by_id[event["id"]] = event
        heads[event["key"]] = event["id"]
    return by_id, heads


def notebook_certificate(events, query):
    """Retain exactly the transitive revision dependencies of the queried head."""
    by_id, heads = _revision_index(events)
    wanted, cur = set(), heads[query]
    while True:
        if cur in wanted:
            raise ValueError("revision cycle")
        wanted.add(cur)
        e = by_id[cur]
        if "ref" not in e:
            break
        cur = e["ref"]
    return [e for e in events if e["id"] in wanted]


def notebook_answer(events, query):
    by_id, heads = _revision_index(events)
    cur, delta = heads[query], 0
    while "ref" in by_id[cur]:
        e = by_id[cur]
        delta += e["delta"]
        cur = e["ref"]
    return by_id[cur]["value"] + delta


def notebook_pilot(count=32):
    results = []
    for seed in range(count):
        events, query = notebook(seed, depth=1+seed%8, distractors=20+seed)
        cert = notebook_certificate(events, query)
        expected = notebook_answer(events, query)
        latest_ids = set(_revision_index(events)[1].values())
        latest = [e for e in events if e["id"] in latest_ids]
        try:
            latest_pass = notebook_answer(latest, query) == expected
        except (KeyError, ValueError):
            latest_pass = False
        results.append({"seed": seed, "full_pass": True, "certificate_pass":
                        notebook_answer(cert, query) == expected, "latest_only_pass": latest_pass,
                        "full_events": len(events), "certificate_events": len(cert),
                        "full_bytes": len(json.dumps(events, separators=(",", ":")).encode()),
                        "certificate_bytes": len(json.dumps(cert, separators=(",", ":")).encode())})
    return {"kind": "symbolic_cpu_pilot_not_llm_evaluation", "rows": results}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--audit", type=Path)
    p.add_argument("--notebook-pilot", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = {}
    if args.audit:
        report["handoff_audit"] = audit_handoff(args.audit)
    if args.notebook_pilot:
        report["notebook_pilot"] = notebook_pilot()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
