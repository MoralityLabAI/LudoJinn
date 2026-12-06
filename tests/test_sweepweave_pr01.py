import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / 'persuasive' / 'pr01' / 'sweepweave.py'
spec = importlib.util.spec_from_file_location('pr01_sweepweave', SCRIPT)
sw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sw)


def test_all_exported_choice_trees_replay_all_verified_paths():
    records = sw.records()
    assert len(records) == 28
    assert len({record['case_id'] for record in records}) == len(records)
    checked = 0
    for record in records:
        modes = ('base', 'counterfactual') if 'counterfactual' in record or 'simulation' in record else ('base',)
        for mode in modes:
            world, audit = sw.compile_world(record, mode)
            pages = {p['id']: p for p in world['encounters']}
            assert len(pages) == len(world['encounters']) == len(audit)
            if 'simulation' in record:
                expected = sw.player.simulation.enumerate_runs(record['simulation'], mode)
            else:
                game = sw.player.variant(record) if mode == 'counterfactual' else record['game']
                expected = sw.player.paths(game)
            for run in expected:
                page = pages['page_0']
                for action in run['actions']:
                    option = next(o for o in page['options'] if o['text_script']['value'] == action)
                    reaction = option['reactions'][0]
                    page = pages[reaction['consequence_id']]
                    assert reaction['text_script']['value'] in page['text_script']['value']
                result = audit[page['id']]
                assert not page['options']
                assert result['actions'] == run['actions']
                assert result['ending'] == run['ending']
                if 'simulation' in record:
                    assert result['state'] == run['state']
                else:
                    assert result['state']['score'] == run['score']
                    assert result['state']['cost'] == run['cost']
                assert 'Ending: ' + run['ending'] in page['text_script']['value']
                checked += 1
    assert checked == 639


def test_hidden_values_not_in_unrevealed_page_text():
    record = next(r for r in sw.records() if r['case_id'] == 'simulation-blind-pantry')
    world, audit = sw.compile_world(record)
    for page in world['encounters']:
        values = audit[page['id']]['state']
        if values['inspected'] == 0:
            assert 'need:' not in page['text_script']['value'].lower()
        else:
            assert f"need: {values['need']}" in page['text_script']['value']


def test_original_prototypes_do_not_invent_counterfactual():
    with pytest.raises(ValueError, match='no counterfactual'):
        sw.compile_world(sw.records()[0], 'counterfactual')
