from dataclasses import replace

import pytest

from gamejinn.allocation import DEPTH, AllocationTRM, PairedRollout, file_sha256
from gamejinn.allocation_trial import load_policy, score
from gamejinn.control import LABELS, ControlMesh, RecursiveRouter
from gamejinn.data import make_cases
from gamejinn.experiment import digest, store


def example(competency, expert, base, specialist):
    scores = {skill: float(skill == competency) for skill in LABELS}
    return PairedRollout(competency, "dev", "world", competency, scores, expert, base, specialist)


def test_train_serializes_and_refuses_unobserved_actions(tmp_path):
    good = example("performance", "systems", False, True)
    bad = example("art_assets", "visual", True, False)
    model = AllocationTRM.fit([good, bad])
    expected = model.select(good.skills, "systems", {"systems"})
    assert expected["selected"] == "systems"
    assert len(expected["predicted_gain_by_pass"]) == DEPTH
    assert model.select(good.skills, "systems", {"narrative"})["selected"] == "base"
    assert model.select(bad.skills, "visual", {"visual"})["selected"] == "base"
    with pytest.raises(ValueError, match="development pairs"):
        AllocationTRM.fit([replace(good, split="test")])
    with pytest.raises(ValueError, match="development pairs"):
        AllocationTRM.fit([replace(good, expert_pass=None)])
    with pytest.raises(ValueError, match="unobserved action"):
        score([replace(good, expert_pass=None)], lambda row: "systems")
    artifact = tmp_path / "trm-allocator.npz"
    model.save(artifact)
    assert AllocationTRM.load(artifact).select(good.skills, "systems", {"systems"}) == expected


def test_mesh_routes_the_checkpoint_and_reconciliation():
    good = example("performance", "systems", False, True)
    bad = example("art_assets", "visual", True, False)
    model = AllocationTRM.fit([good, bad])
    skill_router = RecursiveRouter.fit(list(make_cases("train")))
    mesh = ControlMesh(skill_router, allocator=model)
    checkpoints = {"systems": "sys-v1", "visual": "vis-v1"}
    cases = list(make_cases("dev"))

    class SampleLog:
        def __init__(self):
            self.calls = []

        def sample(self, checkpoint, messages, *, max_tokens):
            self.calls.append(checkpoint)
            return {"text": "{}", "generated_tokens": 4}

    backend = SampleLog()
    trace = mesh.run(next(case.visible() for case in cases if case.competency == "performance"),
                     backend, checkpoints, 100)
    assert trace["allocation"]["selected"] == "systems"
    assert backend.calls == ["sys-v1", "sys-v1"]
    backend = SampleLog()
    trace = mesh.run(next(case.visible() for case in cases if case.competency == "art_assets"),
                     backend, checkpoints, 100)
    assert trace["allocation"]["selected"] == "base"
    assert backend.calls == [None, None]


def test_policy_checks_checkpoint_and_weight_lineage(tmp_path):
    model = AllocationTRM.fit([example("performance", "systems", False, True)])
    weights = tmp_path / "trm-allocator.npz"
    model.save(weights)
    router = tmp_path / "router.npz"
    router.write_bytes(b"frozen skill router")
    plan = {"run": "pilot"}
    selection = {"selected_trained": "round-1", "sampling": {"systems": "sys-v1"}}
    store(tmp_path / "protocol.json", {
        "parent_plan_sha256": digest(plan), "expert_arm": "round-1",
        "expert_checkpoints_sha256": digest(selection["sampling"]),
        "skill_router_sha256": file_sha256(router), "weights_sha256": file_sha256(weights), "min_gain": 0.15,
    })
    assert load_policy(tmp_path, plan, selection, router).depth == DEPTH
    with pytest.raises(ValueError, match="does not match"):
        load_policy(tmp_path, plan, {**selection, "sampling": {"systems": "different"}}, router)
