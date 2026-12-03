"""GAR-01 adapter for the original GameJinn dungeon contract.

Trusted catalog pilot. Work units count proposed replay transitions, not CPU time
(measured wall time in microseconds is recorded separately). The original verifier
remains authoritative. Only train/dev cases are admitted.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import time

from .data import make_cases
from .verify import assess, replay

_MODULE_DIR = Path(__file__).resolve().parent


def digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def native_binding(revision: str) -> dict:
    """Build a verifiable GAR-01/native-binding/v1 metadata record for LudoJinn."""
    from .experiment import manifest

    return {
        "schema": "GAR-01/native-binding/v1",
        "benchmark_id": "LudoJinn",
        "repository_url": "https://github.com/MoralityLabAI/LudoJinn",
        "revision": revision,
        "entrypoint": "gamejinn.gar01:DungeonBackend",
        "independent_unit": "gamejinn_world_root",
        "evaluator_sha256": file_sha256(_MODULE_DIR / "verify.py"),
        "candidate_catalog_sha256": file_sha256(_MODULE_DIR / "gar01.py"),
        "root_manifest_sha256": digest(manifest()),
        "headless": True,
        "actor_receives_final_roots": False,
    }


@dataclass(frozen=True)
class Task:
    case: object

    @property
    def split(self):
        return self.case.split

    @property
    def root_id(self):
        return self.case.id

    @property
    def world_root(self):
        return self.case.root

    @property
    def family(self):
        return "ludojinn_dungeon"

    def public_brief(self):
        return self.case.visible()


def tasks(split):
    if split not in ("train", "dev"):
        raise ValueError("train/dev only")
    return tuple(Task(c) for c in make_cases(split) if c.verifier == "dungeon")


class DungeonBackend:
    def candidates(self, task):
        return ("reference", "direct", "bad_gate")

    def probe_budget(self, task, probe):
        if probe == "smoke":
            return {"work_units": 32, "oracle_calls": 1}
        if probe == "stress":
            return {"work_units": 64, "oracle_calls": 1}
        raise ValueError("unknown probe")

    def artifact(self, task, candidate):
        if candidate not in self.candidates(task):
            raise ValueError("unknown candidate")
        i = task.case.inputs
        start, pickup, gate = i["start"], i["pickup_room"], i["gate_room"]
        other = next(r for r in sorted(i["rooms"][start]) if r not in (pickup, gate))
        edges = [
            {"from": a, "to": b, "requires": i["pickup"] if b == gate else None}
            for a, neighbors in i["rooms"].items()
            for b in neighbors
        ]
        win = [start, pickup, start, gate, start]
        if candidate == "reference":
            win = [start, other] + win
        locked = [start, gate] if candidate != "bad_gate" else [start, pickup, start, gate]
        return {"edges": edges, "win_replay": win, "locked_replay": locked}

    def _smoke_checks(self, case, artifact):
        """Execute ONLY the smoke checks (wiring + win_replay) without running locked_replay."""
        inputs = case.inputs
        target = {
            (a, b): inputs["pickup"] if b == inputs["gate_room"] else None
            for a, neighbors in inputs["rooms"].items()
            for b in neighbors
        }
        edges = artifact["edges"]
        valid = type(edges) is list and all(
            type(e) is dict
            and set(e) == {"from", "to", "requires"}
            and all(type(e[k]) is str for k in ("from", "to"))
            for e in edges
        )
        actual = {(e["from"], e["to"]): e["requires"] for e in edges} if valid else {}
        wiring = valid and len(edges) == len(actual) and actual == target
        playable = wiring and replay(inputs, actual, artifact["win_replay"], negative=False)
        return {"wiring": wiring, "playable": playable}

    def evaluate(self, task, candidate, probe):
        if task.split not in ("train", "dev"):
            raise ValueError("train/dev only")
        self.probe_budget(task, probe)
        artifact = self.artifact(task, candidate)
        t0 = time.perf_counter_ns()
        if probe == "smoke":
            checks = self._smoke_checks(task.case, artifact)
            passed = all(checks.values())
            work_units = len(artifact["win_replay"]) - 1
        else:
            result = assess(task.case, json.dumps(artifact))
            checks = result["checks"]
            passed = bool(result["pass"])
            work_units = sum(len(artifact[k]) - 1 for k in ("win_replay", "locked_replay"))
        elapsed_us = max(1, (time.perf_counter_ns() - t0) // 1000)
        return {
            "candidate": candidate,
            "probe": probe,
            "passed": passed,
            "work_units": work_units,
            "elapsed_us": elapsed_us,
            "oracle_calls": 1,
            "artifact_sha256": digest(artifact),
            "workload_sha256": digest(task.case.visible()),
            "checks": checks,
        }


def _aggregate_by_policy(rows):
    """Group receipts by policy and independent world root."""
    by_policy = {}
    for row in rows:
        p = row["policy"]
        by_policy.setdefault(p, []).append(row)
    summary = {}
    for policy, group in sorted(by_policy.items()):
        roots = {}
        for r in group:
            root = r["root_id"].split("-")[0]
            roots.setdefault(root, []).append(r)
        root_gains = {
            root: str(sum(Fraction(x["verified_gain"]) for x in items) / len(items))
            for root, items in sorted(roots.items())
        }
        summary[policy] = {
            "episodes": len(group),
            "independent_roots": len(roots),
            "accepted": sum(1 for r in group if r["accepted"]),
            "success": sum(1 for r in group if r["success"]),
            "mean_verified_gain": str(sum(Fraction(r["verified_gain"]) for r in group) / len(group)),
            "mean_experiments_spent": str(
                Fraction(sum(r["budget"]["spent"]["experiment_units"] for r in group), len(group))
            ),
            "mean_work_spent": str(
                Fraction(sum(r["budget"]["spent"]["work_units"] for r in group), len(group))
            ),
            "root_mean_gains": root_gains,
        }
    return summary


def run(output, *, exist_ok=False, revision="4d57ec854297195becdd5e3b427bcf18543fffb6"):
    """Run actual GAR episodes; retain train trajectories and dev aggregate."""
    from spiral_ln.evaluation_gar01 import Episode, run_policy, validate_native_binding
    from .experiment import manifest

    out = Path(output)
    out.mkdir(parents=True, exist_ok=exist_ok)
    binding = native_binding(revision)
    validate_native_binding(binding)

    backend = DungeonBackend()
    train_rows, dev_rows, trajectories = [], [], []
    for split in ("train", "dev"):
        for task in tasks(split):
            for policy in ("fixed_candidate", "round_robin", "random", "smoke_greedy", "audit_first"):
                ledger_path = out / f"{task.root_id}-{policy}.sqlite"
                if exist_ok:
                    for p in (ledger_path, ledger_path.with_suffix(".sqlite.claim"), Path(str(ledger_path) + ".claim")):
                        if p.exists():
                            p.unlink()
                episode = Episode(task, ledger_path, backend=backend, experiments=4)
                receipt = run_policy(
                    episode,
                    policy,
                    policy_seed=int(digest([task.root_id, policy])[:8], 16),
                    fixed_candidate="direct",
                )
                row = {"policy": policy, "world_root": task.world_root, **receipt}
                if split == "train":
                    train_rows.append(row)
                    trajectories.append(episode.export_training())
                else:
                    dev_rows.append(row)

    report = {
        "schema": "LudoJinn/GAR-01/dungeon-pilot/v2",
        "native_binding": binding,
        "manifest": manifest(),
        "metric": "proposed replay transitions (smoke=win_replay only, stress=win+locked); wall time recorded separately in elapsed_us",
        "native_verifier": "gamejinn.verify.assess",
        "model_calls": 0,
        "evidence_class": "trusted fixed-catalog development pilot",
        "train_aggregate": _aggregate_by_policy(train_rows),
        "dev_aggregate": _aggregate_by_policy(dev_rows),
        "rows": train_rows,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "train.jsonl").write_text(
        "".join(json.dumps(t, sort_keys=True) + "\n" for t in trajectories), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    import sys

    run(sys.argv[1], exist_ok=("--overwrite" in sys.argv[2:]))
