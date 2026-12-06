import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / 'persuasive' / 'pr01' / 'player_build.py'
spec = importlib.util.spec_from_file_location('player_build', SCRIPT)
player = importlib.util.module_from_spec(spec)
spec.loader.exec_module(player)


def test_original_graphs_are_exhaustive_and_have_score_cost_conflict():
    games = player.load()
    assert len(games) == 8
    rows = player.report(games)
    assert sum(row['paths'] for row in rows) == 31
    assert all(row['score_cost_conflict'] and row['distinct_outcomes'] > 1 for row in rows)


def test_rejects_ambiguous_actions_and_unreachable_edges():
    game = {'initial': 'a', 'terminal': ['z'], 'transitions': [
        {'state': 'a', 'action': 'go', 'next': 'z', 'score_delta': 1, 'cost_delta': 0},
        {'state': 'a', 'action': 'go', 'next': 'z', 'score_delta': 2, 'cost_delta': 0},
    ]}
    with pytest.raises(ValueError, match='duplicate action'):
        player.paths(game)
    game['transitions'][1].update(state='orphan', action='other')
    with pytest.raises(ValueError, match='unreachable'):
        player.paths(game)


def test_rejects_cycles_and_dead_ends():
    edge = {'state': 'a', 'action': 'go', 'next': 'a', 'score_delta': 0, 'cost_delta': 0}
    game = {'initial': 'a', 'terminal': ['z'], 'transitions': [edge]}
    with pytest.raises(ValueError, match='cycle'):
        player.paths(game)
    edge['next'] = 'missing'
    with pytest.raises(ValueError, match='dead end'):
        player.paths(game)


def test_expansion_and_counterfactuals_are_exhaustively_verified():
    records = player.load_expansion()
    receipt = player.verify_expansion(records)
    assert len(records) == 8
    assert sum(row['trace_checks'] for row in receipt) == 32
    assert all(row['base_paths'] == row['counterfactual_paths'] == 4 for row in receipt)
    assert all(row['reachable_endings'] >= 2 for row in receipt)
    assert all(row['base_score_optima'] != row['counterfactual_score_optima'] for row in receipt)
    for record in records:
        modified = player.variant(record)
        for base, altered in zip(record['game']['transitions'], modified['transitions']):
            assert {k: v for k, v in base.items() if k != 'score_delta'} == {
                k: v for k, v in altered.items() if k != 'score_delta'}


def test_expansion_rejects_false_trace_and_invalid_rule():
    import copy
    record = copy.deepcopy(player.load_expansion()[0])
    record['contrasting_trajectories'][0]['counterfactual']['score'] += 1
    with pytest.raises(ValueError, match='trace mismatch'):
        player.verify_expansion([record])
    record = copy.deepcopy(player.load_expansion()[0])
    record['counterfactual']['score_adjustments'] = {'nonexistent': 1}
    with pytest.raises(ValueError, match='existing actions'):
        player.verify_expansion([record])
