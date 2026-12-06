"""Verify and package the original and expanded game graphs for offline play."""
import copy
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('persuasion_simulation', HERE / 'simulation.py')
simulation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(simulation)


def paths(game):
    """Exhaustively enumerate terminating paths; reject ambiguity, cycles and dead ends."""
    terminals = set(game['terminal'])
    transitions = game['transitions']
    edges = {}
    for edge in transitions:
        key = (edge['state'], edge['action'])
        if key in edges:
            raise ValueError(f'duplicate action: {key}')
        if edge['state'] in terminals:
            raise ValueError('terminal has outgoing transition')
        for field in ('score_delta', 'cost_delta'):
            if type(edge[field]) is not int:
                raise ValueError(f'{field} must be an integer')
        edges[key] = edge
    reached_edges, reached_terminals, results = set(), set(), []

    def visit(state, seen, actions, score, cost):
        if state in terminals:
            reached_terminals.add(state)
            results.append({'actions': actions, 'score': score, 'cost': cost, 'ending': state})
            return
        if state in seen:
            raise ValueError(f'cycle at {state}')
        choices = [e for (s, _), e in edges.items() if s == state]
        if not choices:
            raise ValueError(f'dead end at {state}')
        for e in choices:
            reached_edges.add((e['state'], e['action']))
            visit(e['next'], seen | {state}, actions + [e['action']],
                  score + e['score_delta'], cost + e['cost_delta'])

    visit(game['initial'], set(), [], 0, 0)
    if reached_terminals != terminals or reached_edges != set(edges):
        raise ValueError('unreachable terminal or transition')
    return results


def load():
    records = [json.loads(line) for line in (HERE / 'design-train-sft.jsonl').read_text(encoding='utf-8').splitlines()]
    return [json.loads(r['messages'][1]['content']) for r in records]


def load_expansion():
    return [json.loads(line) for line in (HERE / 'original-expansion.jsonl').read_text(encoding='utf-8').splitlines()]


def load_simulations():
    return [json.loads(line) for line in (HERE / 'simulation-expansion.jsonl').read_text(encoding='utf-8').splitlines()]


def variant(record):
    game = copy.deepcopy(record['game'])
    changes = record['counterfactual']['score_adjustments']
    actions = {edge['action'] for edge in game['transitions']}
    if not changes or not set(changes) <= actions or any(type(x) is not int or x == 0 for x in changes.values()):
        raise ValueError('counterfactual must change existing actions by nonzero integer amounts')
    for edge in game['transitions']:
        edge['score_delta'] += changes.get(edge['action'], 0)
    return game


def verify_expansion(records):
    ids = set()
    result = []
    for record in records:
        if record['case_id'] in ids:
            raise ValueError('duplicate case ID')
        ids.add(record['case_id'])
        if not all(record.get(k) for k in ('mechanism', 'mechanics', 'thematic_interpretation')):
            raise ValueError('missing design explanation')
        game = record['game']
        altered = variant(record)
        original_paths, altered_paths = paths(game), paths(altered)
        if len(game['terminal']) < 2 or len(record['contrasting_trajectories']) < 2:
            raise ValueError('require contrasting paths and distinct endings')
        for label, actual in (('base', original_paths), ('counterfactual', altered_paths)):
            indexed = {tuple(p['actions']): p for p in actual}
            for trace in record['contrasting_trajectories']:
                observed = indexed.get(tuple(trace['actions']))
                if observed is None or any(observed[k] != v for k, v in trace[label].items()):
                    raise ValueError(f'{record["case_id"]}: {label} trace mismatch')
        traces = record['contrasting_trajectories']
        if traces[0]['base']['ending'] == traces[1]['base']['ending']:
            raise ValueError('contrasting trajectories must have distinct endings')
        if not any(t['base']['score'] != t['counterfactual']['score'] for t in traces):
            raise ValueError('counterfactual does not affect recorded trajectories')
        if not any(a['score'] > b['score'] and a['cost'] > b['cost'] for a in original_paths for b in original_paths):
            raise ValueError('no verified score/cost conflict')
        def optimal(runs):
            best = max(p['score'] for p in runs)
            return sorted('/'.join(p['actions']) for p in runs if p['score'] == best)
        result.append({'case_id': record['case_id'], 'base_paths': len(original_paths),
                       'counterfactual_paths': len(altered_paths), 'reachable_endings': len(game['terminal']),
                       'base_score_optima': optimal(original_paths),
                       'counterfactual_score_optima': optimal(altered_paths),
                       'trace_checks': 2 * len(traces)})
    return result


def report(games):
    output = []
    for game in games:
        runs = paths(game)
        conflict = any(a['score'] > b['score'] and a['cost'] > b['cost'] for a in runs for b in runs)
        output.append({'title': game['title'], 'paths': len(runs), 'terminal_states': len(game['terminal']),
                       'distinct_outcomes': len({(p['score'], p['cost']) for p in runs}),
                       'score_cost_conflict': conflict})
    return output


def main():
    games = load()
    receipt = report(games)
    expanded = load_expansion()
    expansion_receipt = verify_expansion(expanded)
    simulations = load_simulations()
    simulation_receipt = simulation.verify(simulations)
    # JSON embedded in a script element must not permit HTML termination.
    encoded = json.dumps({'original': games, 'expansion': expanded, 'simulations': simulations}, ensure_ascii=True).replace('<', '\\u003c')
    template = (HERE / 'player-template.html').read_text(encoding='utf-8')
    (HERE / 'player.html').write_text(template.replace('__GAME_DATA__', encoded), encoding='utf-8', newline='\n')
    (HERE / 'player-verification.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8', newline='\n')
    (HERE / 'expansion-verification.json').write_text(json.dumps(expansion_receipt, indent=2) + '\n', encoding='utf-8', newline='\n')
    (HERE / 'simulation-verification.json').write_text(json.dumps(simulation_receipt, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
