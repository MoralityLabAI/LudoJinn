from collections import Counter
from dataclasses import replace
from json import dumps, loads

import numpy as np
import pytest

from gamejinn import experiment
from gamejinn.control import ControlMesh, RecursiveRouter
from gamejinn.data import TRACKS, make_cases
from gamejinn.experiment import compare, training_rows
from gamejinn.inkling_tokenizer import final_text
from gamejinn.routing_trial import select_tracks
from gamejinn.storyworld import export_case
from gamejinn.verify import assess, parse


@pytest.fixture(scope="module")
def router():
    return RecursiveRouter.fit(list(make_cases("train")))


def test_cases_are_split_by_world_and_all_reference_artifacts_pass():
    roots = set()
    for split, count in (("train", 216), ("dev", 27), ("test", 27), ("routing_test", 27)):
        cases = list(make_cases(split))
        local_roots = {case.root for case in cases}
        assert not roots & local_roots
        roots |= local_roots
        assert len({case.id for case in cases}) == count
        assert {case.competency for case in cases} == set(TRACKS)
        for case in cases:
            assert assess(case, dumps(case.reference))["pass"], case.id


def test_windows_tokenizer_extracts_only_the_published_answer():
    assert final_text('<|content_thinking|>draft<|end_message|>') == ""
    sample = '<|content_thinking|>draft<|end_message|><|message_model|><|content_text|>{"x":1}<|end_message|>'
    assert final_text(sample) == '{"x":1}'


def test_router_refines_and_serializes(tmp_path, router):
    path = tmp_path / "router.npz"
    router.save(path)
    loaded = RecursiveRouter.load(path)
    for case in make_cases("dev"):
        passes = loaded.route(case.visible())
        assert len(passes) == 3
        assert max(passes[-1], key=passes[-1].get) == case.competency
        assert all(np.isclose(sum(row.values()), 1) for row in passes)
        assert passes[0] != passes[-1]
    with pytest.raises(ValueError):
        RecursiveRouter.fit(list(make_cases("dev")))


def test_mesh_reconciles_contract_without_disclosing_answers(router):
    class Backend:
        def __init__(self):
            self.calls = []

        def sample(self, checkpoint, messages, *, max_tokens):
            self.calls.append((checkpoint, messages, max_tokens))
            return {"text": "{}" if len(self.calls) == 1 else dumps(case.reference),
                    "generated_tokens": 6}

    case = next(c for c in make_cases("dev") if c.verifier == "loot")
    backend = Backend()
    result = ControlMesh(router).run(case.visible(), backend, {"systems": "systems-pilot"}, 200)
    assert result["track"] == "systems"
    assert result["operator"] == "reconcile"
    assert result["unit"]["local_state"] == "valid"
    assert len(backend.calls) == 2
    assert all(checkpoint == "systems-pilot" for checkpoint, _, _ in backend.calls)
    assert backend.calls[-1][-1] == 194
    assert case.reference["mean_shards"] not in backend.calls[-1][1][-1]["content"]
    assert not assess(case, result["attempts"][0]["text"])["pass"]
    assert assess(case, result["attempts"][-1]["text"])["pass"]


def test_replay_requires_correct_gate_and_winning_path():
    case = next(c for c in make_cases("train") if c.verifier == "dungeon")
    early = {**case.reference, "win_replay": ["hub", "down", "hub"]}
    bad = assess(case, dumps(early))
    assert bad["checks"] == {"wiring": True, "playable": False, "gate_regression": True}
    open_gate = loads(dumps(case.reference))
    for edge in open_gate["edges"]:
        edge["requires"] = None
    assert not assess(case, dumps(open_gate))["pass"]


def test_sprite_disconnected_and_math_checks_are_exact():
    sprite = next(c for c in make_cases("train") if c.verifier == "sprite")
    draft = loads(dumps(sprite.reference))
    draft["pixels"][-1] = "o" + draft["pixels"][-1][1:]
    assert not assess(sprite, dumps(draft))["checks"]["connected"]
    loot = next(c for c in make_cases("train") if c.verifier == "loot")
    assert not assess(loot, dumps({**loot.reference, "at_least_one": "1/0"}))["pass"]
    assert parse('{"value": 1, "value": 2}') is None
    assert parse('{"value": NaN}') is None


def test_encounter_export_has_two_real_targets_and_different_trust():
    case = next(c for c in make_cases("train") if c.verifier == "encounter")
    world = export_case(case, case.reference)
    assert world["spools"][0]["starts_active"]
    options = world["encounters"][0]["options"]
    reactions = [option["reactions"][0] for option in options]
    assert {r["consequence_id"] for r in reactions} == {"page_square", "page_lookout"}
    assert {r["after_effects"][0]["to"]["value"] for r in reactions} == {-1, 1}
    with pytest.raises(ValueError):
        export_case(case, {})


def test_selection_guards_regression_and_training_uses_train():
    baseline = {"first": {"macro_pass": 0.5, "by_competency": {"a": 0.75, "b": 0.25}}}
    candidate = {"first": {"macro_pass": 0.65, "by_competency": {"a": 0.35, "b": 0.95}}}
    assert not compare(candidate, baseline, min_gain=0.02, max_drop=0.34)["promote"]
    cases = list(make_cases("train"))
    previous = dict.fromkeys(TRACKS, 1)
    previous["game_design_humanities"] = 0
    rows = training_rows(cases, "narrative", 24, 44, previous)
    criteria = Counter("counterfactual" in target for _, target in rows)
    assert len(rows) == 24 and criteria[True] > criteria[False]
    assert all(row in training_rows(cases, "narrative", 120, 42) for row in rows)


def test_routing_keeps_improving_tracks_and_guards_each_skill():
    baseline = dict.fromkeys(TRACKS, 0.5)
    challenger = dict(baseline, performance=1.0, game_design_humanities=1.0, art_assets=0,
                      character_design=1.0)
    sampling = {"visual": "pixel", "systems": "engine", "narrative": "story"}
    report = {
        "protocol": {"gate": {"min_gain": 0.02, "max_drop": 0.34}},
        "base_dev": {"first": {"by_competency": baseline}},
        "candidates": [{"arm": "round-1", "sampling": sampling,
                        "dev": {"first": {"by_competency": challenger}}}],
    }
    choices, selected = select_tracks(report)
    assert choices["visual"]["arm"] == "base"
    assert selected == {"narrative": "story", "systems": "engine"}


def test_experiment_resumes_and_freezes_before_heldout(tmp_path, monkeypatch):
    heldout = {case.brief for case in make_cases("test")}
    answers = {case.brief: case.reference for split in ("dev", "test") for case in make_cases(split)}
    remote_operations = Counter()
    run = tmp_path / "pilot"

    class Backend:
        def __init__(self, key_file, *, effort, renderer):
            assert effort == 0.2
            assert renderer == "tml"

        def train(self, rows, *, rank, learning_rate, batch_size, seed, name, parent):
            assert len(rows) == 24
            remote_operations["train"] += 1
            if name.endswith("-2"):
                assert parent and parent.endswith("-1-training")
            return {"training": name + "-training", "sampling": name + "-sampling", "metrics": []}

        def sample(self, checkpoint, messages, *, max_tokens):
            remote_operations["sample"] += 1
            brief = loads(messages[1]["content"])["brief"]
            if brief in heldout:
                assert (run / "selection.json").is_file()
            return {"text": dumps(answers[brief]) if checkpoint else "{}", "generated_tokens": 3}

    monkeypatch.setattr(experiment, "TinkerBackend", Backend)
    monkeypatch.setattr("sys.argv", ["experiment", "--out", str(run), "--confirm", "--workers", "1"])
    experiment.main()
    assert remote_operations["train"] == 6
    report = loads((run / "report.json").read_text())
    assert report["frozen"]["promoted_dev"] == "round-1"
    assert report["heldout"]["trained"]["first"]["strict_passes"] == 27
    expected = remote_operations.copy()
    experiment.main()
    assert remote_operations == expected
    monkeypatch.setattr("sys.argv", ["experiment", "--out", str(run)])
    experiment.main()
    assert loads((run / "report.json").read_text()) == report
