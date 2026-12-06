"""Compile bounded PR-01 games into explicit SweepWeave consequence trees.

This is a finite unfolding, not a general-purpose simulation translator. Each
encounter is a specific history, so the player's visible totals are literal
text and choices link to the exact successor history.
"""
import argparse
import copy
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('pr01_player_build', HERE / 'player_build.py')
player = importlib.util.module_from_spec(spec)
spec.loader.exec_module(player)


def pointer(kind, value):
    return {'script_element_type': 'Pointer', 'pointer_type': f'{kind} Constant', 'value': value}


def records():
    original = [json.loads(line) for line in (HERE / 'design-train-sft.jsonl').read_text(encoding='utf-8').splitlines()]
    return ([{'case_id': r['case_id'], 'game': json.loads(r['messages'][1]['content']),
              'mechanics': r['messages'][0]['content']} for r in original]
            + player.load_expansion() + player.load_simulations())


def compile_world(record, mode='base'):
    if mode not in ('base', 'counterfactual'):
        raise ValueError('unknown rule mode')
    simulation = record.get('simulation')
    if simulation:
        player.simulation.enumerate_runs(simulation, mode)
        game = simulation
        title = game['title']
        initial = copy.deepcopy(game['initial'])
    else:
        if mode == 'counterfactual' and 'counterfactual' not in record:
            raise ValueError('this game has no counterfactual')
        game = player.variant(record) if mode == 'counterfactual' else record['game']
        player.paths(game)
        title = game['title']
        initial = {'position': game['initial'], 'score': 0, 'cost': 0}
    nodes = []
    audit = {}
    def visit(state, actions, feedback):
        index = len(nodes)
        node_id = f'page_{index}'
        node = {'id': node_id, 'depth': len(actions), 'feedback': feedback, 'options': []}
        nodes.append(node)
        if simulation:
            terminal = len(actions) == game['turns']
            ending = player.simulation.ending(game, state) if terminal else None
            visible = {k: v for k, v in state.items() if k in game['visible'] or
                       (k in game.get('reveal', {}) and state[game['reveal'][k]] > 0)}
            choices = [] if terminal else [a for a in game['actions'] if player.simulation.matches(state, a['when'])]
        else:
            terminal = state['position'] in game['terminal']
            ending = state['position'] if terminal else None
            visible = {'score': state['score'], 'cost': state['cost'], 'state': state['position']}
            choices = [] if terminal else [e for e in game['transitions'] if e['state'] == state['position']]
        audit[node_id] = {'actions': actions, 'state': copy.deepcopy(state), 'visible': visible, 'ending': ending}
        for choice in choices:
            name = choice['id'] if simulation else choice['action']
            if simulation:
                next_state = player.simulation.step(game, state, name, mode)
            else:
                next_state = {'position': choice['next'], 'score': state['score'] + choice['score_delta'],
                              'cost': state['cost'] + choice['cost_delta']}
            target = visit(next_state, actions + [name], choice['feedback'])
            node['options'].append({'name': name, 'target': target, 'feedback': choice['feedback']})
        return node_id
    visit(initial, [], title)
    spool = 'spool_game'
    encounters = []
    option_index = reaction_index = 0
    for n in nodes:
        details = audit[n['id']]
        text = n['feedback'] + '\n' + ' | '.join(f'{key}: {value}' for key, value in details['visible'].items())
        if details['ending'] is not None:
            text += '\nEnding: ' + details['ending']
        options = []
        for opt in n['options']:
            option_index += 1
            reaction_index += 1
            options.append({'id': f'option_{option_index}', 'text_script': pointer('String', opt['name']),
                            'visibility_script': pointer('Boolean', True), 'performability_script': pointer('Boolean', True),
                            'reactions': [{'id': f'reaction_{reaction_index}', 'text_script': pointer('String', opt['feedback']),
                                           'consequence_id': opt['target'], 'after_effects': [],
                                           'desirability_script': pointer('Bounded Number', 1)}]})
        encounters.append({'id': n['id'], 'title': f'Turn {n["depth"]}', 'text_script': pointer('String', text),
                           'connected_spools': [spool], 'characters_present': ['char_player'],
                           'earliest_turn': n['depth'], 'latest_turn': n['depth'],
                           'acceptability_script': pointer('Boolean', True),
                           'desirability_script': pointer('Bounded Number', 0), 'options': options,
                           'creation_index': len(encounters), 'creation_time': 0, 'modified_time': 0})
    world = {'IFID': f'SW-GAMEJINN-{record["case_id"].upper()}-{mode.upper()}',
             'storyworld_title': title, 'storyworld_author': 'GameJinn', 'sweepweave_version': '0.1.9',
             'about_text': pointer('String', record.get('mechanics', title)),
             'css_theme': 'dark', 'debug_mode': False, 'display_mode': 1,
             'creation_time': 0, 'modified_time': 0, 'language': 'en',
             'characters': [{'id': 'char_player', 'name': 'Player', 'bnumber_properties': {}}],
             'authored_properties': [],
             'spools': [{'id': spool, 'spool_name': title, 'spool_type': 'General', 'creation_index': 0,
                         'starts_active': True, 'creation_time': 0, 'modified_time': 0,
                         'encounters': [n['id'] for n in nodes]}],
             'encounters': encounters,
             'unique_id_seeds': {'character': 1, 'spool': 1, 'encounter': len(nodes),
                                 'option': option_index, 'reaction': reaction_index, 'authored_property': 0}}
    return world, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case_id')
    parser.add_argument('output', type=Path)
    parser.add_argument('--mode', choices=('base', 'counterfactual'), default='base')
    parser.add_argument('--gptstoryworld', type=Path, help='checkout with validator and SWMD converter')
    args = parser.parse_args()
    record = next((r for r in records() if r['case_id'] == args.case_id), None)
    if record is None:
        parser.error('unknown case ID')
    world, _ = compile_world(record, args.mode)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(world, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    if args.gptstoryworld:
        sys.path.insert(0, str(HERE.parents[1]))
        from gamejinn.storyworld import verify_and_convert
        print(json.dumps(verify_and_convert(args.gptstoryworld, args.output), indent=2))


if __name__ == '__main__':
    main()
