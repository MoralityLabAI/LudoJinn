"""Bounded deterministic resource simulations used by the offline game gym."""
import copy


def matches(state, conditions):
    return all((state[c['var']] >= c['value'] if c['op'] == 'ge' else
                state[c['var']] <= c['value'] if c['op'] == 'le' else
                state[c['var']] == c['value'] if c['op'] == 'eq' else
                (_ for _ in ()).throw(ValueError('unknown condition operator'))) for c in conditions)


def apply(state, delta):
    for key, value in delta.items():
        if key not in state or type(value) is not int:
            raise ValueError('invalid delta')
        state[key] += value
        if key != 'score' and state[key] < 0:
            raise ValueError('negative resource')


def step(game, state, action_name, mode='base'):
    actions = [a for a in game['actions'] if a['id'] == action_name]
    if len(actions) != 1 or not matches(state, actions[0]['when']):
        raise ValueError('unavailable action')
    action = actions[0]
    result = copy.deepcopy(state)
    apply(result, action['delta'])
    if mode == 'counterfactual':
        apply(result, {'score': game['counterfactual']['score_adjustments'].get(action_name, 0)})
    for agent in game.get('agents', []):
        if matches(result, agent['when']):
            apply(result, agent['delta'])
    for effect in game['effects']:
        if matches(result, effect['when']):
            apply(result, effect['delta'])
    return result


def ending(game, state):
    for entry in game['endings']:
        if matches(state, entry['when']):
            return entry['id']
    raise ValueError('no matching ending')


def enumerate_runs(game, mode='base'):
    if mode not in ('base', 'counterfactual'):
        raise ValueError('unknown mode')
    if type(game['turns']) is not int or not 1 <= game['turns'] <= 6:
        raise ValueError('invalid horizon')
    if len({a['id'] for a in game['actions']}) != len(game['actions']):
        raise ValueError('duplicate action')
    keys = set(game['initial'])
    if 'score' not in keys or any(type(v) is not int or (k != 'score' and v < 0) for k, v in game['initial'].items()):
        raise ValueError('invalid initial state')
    if not set(game['visible']) <= keys or not set(game.get('reveal', {})) <= keys:
        raise ValueError('invalid visibility')
    if any(v not in keys for v in game.get('reveal', {}).values()):
        raise ValueError('invalid reveal trigger')
    def check_conditions(conditions):
        if not isinstance(conditions, list):
            raise ValueError('conditions must be a list')
        for condition in conditions:
            if condition.get('var') not in keys or condition.get('op') not in ('ge', 'le', 'eq') or type(condition.get('value')) is not int:
                raise ValueError('invalid condition')
    def check_delta(delta):
        if not isinstance(delta, dict) or any(k not in keys or type(v) is not int for k, v in delta.items()):
            raise ValueError('invalid delta')
    if not game['actions'] or not game['endings']:
        raise ValueError('missing actions or endings')
    for action in game['actions']:
        if not action.get('id') or not isinstance(action.get('feedback'), str):
            raise ValueError('invalid action')
        check_conditions(action['when'])
        check_delta(action['delta'])
    for effect in game['effects']:
        check_conditions(effect['when'])
        check_delta(effect['delta'])
    agents = game.get('agents', [])
    if len({a['id'] for a in agents}) != len(agents):
        raise ValueError('duplicate agent')
    for agent in agents:
        if not agent.get('id'):
            raise ValueError('invalid agent')
        check_conditions(agent['when'])
        check_delta(agent['delta'])
    for entry in game['endings']:
        if not entry.get('id'):
            raise ValueError('invalid ending')
        check_conditions(entry['when'])
    adjustments = game['counterfactual']['score_adjustments']
    if not adjustments or not set(adjustments) <= {a['id'] for a in game['actions']} or any(type(v) is not int or v == 0 for v in adjustments.values()):
        raise ValueError('invalid counterfactual')
    result = []
    def walk(state, actions):
        if len(actions) == game['turns']:
            result.append({'actions': actions, 'state': state, 'ending': ending(game, state)})
            return
        available = [a for a in game['actions'] if matches(state, a['when'])]
        if not available:
            raise ValueError('nonterminal state has no available actions')
        for action in available:
            walk(step(game, state, action['id'], mode), actions + [action['id']])
    walk(copy.deepcopy(game['initial']), [])
    declared = {e['id'] for e in game['endings']}
    if len(declared) != len(game['endings']) or {r['ending'] for r in result} != declared:
        raise ValueError('duplicate or unreachable ending')
    return result


def verify(records):
    receipt = []
    ids = set()
    for record in records:
        if record['case_id'] in ids or not all(record.get(k) for k in ('mechanism', 'mechanics', 'thematic_interpretation')):
            raise ValueError('duplicate ID or missing design description')
        ids.add(record['case_id'])
        game = record['simulation']
        runs = {mode: enumerate_runs(game, mode) for mode in ('base','counterfactual')}
        if len(record['contrasting_trajectories']) < 2:
            raise ValueError('missing contrasting trajectories')
        for trace in record['contrasting_trajectories']:
            for mode in runs:
                match = next((r for r in runs[mode] if r['actions'] == trace['actions']), None)
                if match is None or match['state'] != trace[mode]['state'] or match['ending'] != trace[mode]['ending']:
                    raise ValueError('trace mismatch')
        if record['contrasting_trajectories'][0]['base']['ending'] == record['contrasting_trajectories'][1]['base']['ending']:
            raise ValueError('paths have same ending')
        if not any(trace['base']['state']['score'] != trace['counterfactual']['state']['score']
                   for trace in record['contrasting_trajectories']):
            raise ValueError('counterfactual does not affect recorded trajectories')
        receipt.append({'case_id': record['case_id'], 'base_paths': len(runs['base']),
                        'counterfactual_paths': len(runs['counterfactual']),
                        'endings': sorted({r['ending'] for r in runs['base']}),
                        'trace_checks': 2 * len(record['contrasting_trajectories'])})
    return receipt
