"""CPU-only tests for the NEON-LUDO-02 executable scaffolding."""
import json
from pathlib import Path
import random
import shutil
import tempfile

import pytest

from gamejinn.neon02 import (
    audit_handoff, case_manifest, fresh_cases, seed_commitment,
    native_training_examples, notebook_pilot, score, paired_cluster_test,
    fit_router, route_batch,
)
from gamejinn.gar03 import POLICIES, make_pair, run_transfer
from gamejinn.hex03 import CompiledDistance, build_kernel, reference_distance, min_reply_distance, INF
from gamejinn.verify import assess

TRAIN = "1"*64
DEV = "2"*64
TEST_ONLY_CONFIRM = "3"*64


def test_prospective_gate_and_root_disjointness():
    train = list(fresh_cases("nl02_train", TRAIN, count=2))
    dev = list(fresh_cases("nl02_dev", DEV, count=2))
    assert len(train) == len(dev) == 18
    assert not ({c.root for c in train} & {c.root for c in dev})
    assert case_manifest(train) == case_manifest(fresh_cases("nl02_train", TRAIN, count=2))
    assert all(assess(c, json.dumps(c.reference))["pass"] for c in train+dev)
    with pytest.raises(PermissionError):
        list(fresh_cases("nl02_confirm", TEST_ONLY_CONFIRM))
    commitment = seed_commitment(TEST_ONLY_CONFIRM)
    freeze = {k: "a"*64 for k in ("policy_sha256", "checkpoint_sha256",
                                 "config_sha256", "train_manifest_sha256")}
    freeze["confirm_seed_commitment"] = commitment
    with pytest.raises(PermissionError):
        list(fresh_cases("nl02_confirm", DEV, commitment=commitment, freeze=freeze))
    test = list(fresh_cases("nl02_confirm", TEST_ONLY_CONFIRM,
                            commitment=commitment, freeze=freeze, count=1))
    assert len(test) == 9
    assert not {c.root for c in test} & {c.root for c in train+dev}


def test_first_party_examples():
    rows = list(native_training_examples(TRAIN))
    assert len(rows) == 288
    assert len({r["record_sha256"] for r in rows}) == 288
    assert all(r["verifier"]["pass"] and r["split"] == "nl02_train" for r in rows)


def test_handoff_remains_restricted():
    p = Path(__file__).resolve().parents[1] / "benchmarks/neon-ludo-01-datagoblin-lanes"
    audit = audit_handoff(p)
    assert audit["records"] == 502
    assert audit["larger_model_training_permitted"] is False
    assert audit["requires_independent_rights_review"] is True
    assert audit["quarantined_eval_records"] == 471
    # Audit findings are retained even if the historical bytes/hashes disagree.
    assert isinstance(audit["problems"], list)


def test_metrics_and_cluster_signflip():
    a = [{"case_id": str(i), "root": str(i), "competency": "skill", "passed": True}
         for i in range(6)]
    b = [dict(r, passed=False) for r in a]
    assert score(a)["micro"] == 1
    assert paired_cluster_test(a,b)["p"] == 0.03125
    with pytest.raises(ValueError):
        paired_cluster_test(a,b[:-1])
    with pytest.raises(ValueError):
        score(a+[a[0]])
    rows = [dict(a[0], competency="other", passed=False)] + [
        dict(r, passed=True) for r in a[1:]]
    assert score(rows)["micro"] == 5/6
    assert score(rows)["macro"] == .5


def test_router_budget_and_training_firewall():
    data = [{"split": "nl02_train", "permitted_for_target": True,
             "competency": "math", "api_pass": True, "local_pass": False}]*8
    data += [{"split": "nl02_train", "permitted_for_target": True,
              "competency": "art", "api_pass": False, "local_pass": True}]*8
    policy = fit_router(data, api_penalty=.1)
    assert route_batch(policy, [{"competency":"math"},{"competency":"art"},
                                {"competency":"math"}], api_budget=1) == ["api","local","local"]
    with pytest.raises(PermissionError):
        fit_router([dict(data[0], split="neon_confirm")])
    with pytest.raises(PermissionError):
        fit_router([dict(data[0], permitted_for_target=False)])


def test_revision_certificate():
    rows = notebook_pilot()["rows"]
    assert len(rows) == 32
    assert all(r["certificate_pass"] and r["full_pass"] for r in rows)
    assert not any(r["latest_only_pass"] for r in rows)
    assert all(r["certificate_bytes"] < r["full_bytes"] for r in rows)


def test_gar03_heldout_workload_and_transfer():
    task, grade, mapping = make_pair("multi_gate_dungeon","nl02_dev",0,DEV)
    assert task.root_id != grade.root_id and task.world_seed != grade.world_seed
    assert len(set(mapping.values())) == 4
    with pytest.raises(PermissionError):
        make_pair("multi_gate_dungeon","nl02_confirm",0,TEST_ONLY_CONFIRM)
    report = run_transfer(TRAIN, DEV, count_per_family=1, train_count=1, repeats=3)
    assert set(report["summary"]) == set(POLICIES)
    assert len(report["rows"]) == 4*len(POLICIES)
    assert all(r["probes"] == 4 for r in report["rows"])
    assert all(r["grade"]["gain"] == 0 for r in report["rows"] if not r["grade"]["passed"])
    assert all(len(r["grade"]["trial_us"]) == 3 for r in report["rows"])
    assert all(r["oracle_gain"] >= r["grade"]["gain"] for r in report["rows"])


@pytest.mark.skipif(shutil.which("c++") is None, reason="Linux C++ compiler unavailable")
def test_compiled_hex_and_reply_identity():
    with tempfile.TemporaryDirectory() as tmp:
        kernel = CompiledDistance(build_kernel(tmp))
        rng = random.Random(421)
        boards = [[0]*169, [1]*169, [2]*169]
        for _ in range(64):
            boards.append([rng.choices((0,1,2),weights=(4,3,3))[0] for _ in range(169)])
        for colour in (1,2):
            expected = [reference_distance(b,colour) for b in boards]
            assert kernel.distance_list(boards,colour) == expected
            assert expected[0] == 13
            for b in boards[:1]+boards[3:11]:
                alternatives = []
                for i,x in enumerate(b):
                    if x == 0:
                        after = b[:]
                        after[i] = colour
                        alternatives.append(after)
                assert alternatives
                assert min(kernel.distance_list(alternatives,colour)) == min_reply_distance(reference_distance(b,colour))
