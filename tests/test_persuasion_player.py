import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / 'research' / 'persuasive-games' / 'pr01' / 'player_build.py'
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
