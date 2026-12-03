"""GAR-01 adapter for the original GameJinn dungeon contract.

Trusted catalog pilot. Work units count proposed replay transitions, not CPU time.
The original verifier remains authoritative. Only train/dev cases are admitted.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from .data import make_cases
from .verify import assess

def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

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
        if probe not in ("smoke", "stress"):
            raise ValueError("unknown probe")
        return {"work_units": 64, "oracle_calls": 1}

    def artifact(self, task, candidate):
        if candidate not in self.candidates(task):
            raise ValueError("unknown candidate")
        i = task.case.inputs
        start, pickup, gate = i["start"], i["pickup_room"], i["gate_room"]
        other = next(r for r in i["rooms"][start] if r not in (pickup, gate))
        edges = [{"from": a, "to": b, "requires": i["pickup"] if b == gate else None}
                 for a, neighbors in i["rooms"].items() for b in neighbors]
        win = [start, pickup, start, gate, start]
        if candidate == "reference":
            win = [start, other] + win
        locked = [start, gate] if candidate != "bad_gate" else [start, pickup, start, gate]
        return {"edges": edges, "win_replay": win, "locked_replay": locked}

    def evaluate(self, task, candidate, probe):
        if task.split not in ("train", "dev"):
            raise ValueError("train/dev only")
        self.probe_budget(task, probe)
        artifact = self.artifact(task, candidate)
        result = assess(task.case, json.dumps(artifact))
        checks = result["checks"]
        passed = all(checks[k] for k in ("wiring", "playable")) if probe == "smoke" else result["pass"]
        # Smoke reports only purchased checks. It still executes the full verifier,
        # and charges the same transition count as stress.
        return {"candidate": candidate, "probe": probe, "passed": passed,
                "work_units": sum(len(artifact[k])-1 for k in ("win_replay", "locked_replay")),
                "oracle_calls": 1, "artifact_sha256": digest(artifact),
                "workload_sha256": digest(task.case.visible()),
                "checks": {k: checks[k] for k in ("wiring", "playable")} if probe == "smoke" else checks}

def run(output):
    """Run actual GAR episodes; retain train trajectories and dev aggregate only."""
    from pathlib import Path
    from spiral_ln.evaluation_gar01 import Episode, run_policy
    from .experiment import manifest
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    backend = DungeonBackend()
    rows, trajectories = [], []
    for split in ("train", "dev"):
        for task in tasks(split):
            for policy in ("fixed_candidate", "round_robin", "random", "smoke_greedy", "audit_first"):
                episode = Episode(task, out / f"{task.root_id}-{policy}.sqlite", backend=backend, experiments=4)
                receipt = run_policy(episode, policy, policy_seed=int(digest([task.root_id, policy])[:8], 16), fixed_candidate="direct")
                rows.append({"policy": policy, **receipt})
                if split == "train":
                    trajectories.append(episode.export_training())
    report = {"schema": "LudoJinn/GAR-01/dungeon-pilot/v1", "manifest": manifest(),
              "metric": "proposed replay transitions; deliberate detour baseline",
              "native_verifier": "gamejinn.verify.assess", "model_calls": 0,
              "evidence_class": "trusted fixed-catalog development pilot",
              "rows": rows}
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    (out / "train.jsonl").write_text("".join(json.dumps(t, sort_keys=True)+"\n" for t in trajectories))
    return report

if __name__ == "__main__":
    import sys
    run(sys.argv[1])
