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
    assert len(records) == 11
    assert sum(row['trace_checks'] for row in receipt) == 44
    assert all(row['base_paths'] == row['counterfactual_paths'] >= 2 for row in receipt)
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


def test_resource_simulations_cover_paths_and_known_traces():
    records = player.load_simulations()
    receipts = player.simulation.verify(records)
    assert len(records) == 9
    assert sum(r['base_paths'] for r in receipts) == 262
    assert sum(r['trace_checks'] for r in receipts) == 36
    assert all(len(r['endings']) >= 2 for r in receipts)
    pantry = records[1]['simulation']
    assert 'need' not in pantry['visible'] and pantry['reveal']['need'] == 'inspected'
    with pytest.raises(ValueError, match='unavailable'):
        state = pantry['initial'].copy()
        state['food'] = 0
        player.simulation.step(pantry, state, 'auction')


def test_resource_verifier_rejects_corrupt_trace():
    import copy
    record = copy.deepcopy(player.load_simulations()[0])
    record['contrasting_trajectories'][0]['counterfactual']['state']['score'] += 1
    with pytest.raises(ValueError, match='trace mismatch'):
        player.simulation.verify([record])


def test_simulation_rejects_invalid_conditions_and_negative_resources():
    import copy
    game = copy.deepcopy(player.load_simulations()[0]['simulation'])
    game['effects'][0]['when'][0]['op'] = 'unknown'
    with pytest.raises(ValueError, match='invalid condition'):
        player.simulation.enumerate_runs(game)
    game = copy.deepcopy(player.load_simulations()[0]['simulation'])
    game['actions'][0]['delta']['lanterns'] = -3
    with pytest.raises(ValueError, match='negative resource'):
        player.simulation.enumerate_runs(game)


def test_named_agents_act_in_order_and_respect_access():
    records = {r['case_id']: r for r in player.load_simulations()}
    game = records['simulation-tide-relay']['simulation']
    first = player.simulation.step(game, game['initial'], 'ring')
    assert (first['ferry_a'], first['ferry_b']) == (1, 0)
    second = player.simulation.step(game, first, 'waive')
    assert (second['ferry_a'], second['ferry_b']) == (1, 1)
    game = records['simulation-bench-chorus']['simulation']
    first = player.simulation.step(game, game['initial'], 'invite')
    assert (first['alba'], first['bo'], first['cai']) == (1, 1, 1)
