"""Verify and package the eight existing original SFT game graphs for offline play."""
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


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
    # JSON embedded in a script element must not permit HTML termination.
    encoded = json.dumps(games, ensure_ascii=True).replace('<', '\\u003c')
    template = (HERE / 'player-template.html').read_text(encoding='utf-8')
    (HERE / 'player.html').write_text(template.replace('__GAME_DATA__', encoded), encoding='utf-8', newline='\n')
    (HERE / 'player-verification.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
