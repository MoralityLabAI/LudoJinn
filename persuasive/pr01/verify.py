"""Independent replay and validation. No third-party dependencies."""
import json, pathlib, collections, hashlib
P=pathlib.Path(__file__).parent
def load(f):return [json.loads(x) for x in (P/f).read_text().splitlines()]
roots={}; count=0; design_count=0
for s in ('train','dev','heldout'):
 cases=load(s+'.jsonl'); gold={r['case_id']:r['gold'] for r in load(s+'-gold.jsonl')}
 assert len(cases)==len(gold)
 for c in cases:
  root=c['root_id']; assert roots.setdefault(root,s)==s
  i=c['inputs']; a=i['actions']; d={x['id']:x for x in a}; p=i['penalty']
  orig=sorted(d,key=lambda k:(-d[k]['points'],k))[0]
  new={k:d[k]['points']-p*d[k]['cost'] for k in d}; best=sorted(k for k in new if new[k]==max(new.values())); opt=best[0]
  if c['task']=='audit':g={'score_optimal_action':orig,'cost_at_optimum':d[orig]['cost']}
  elif c['task']=='counterfactual':g={'repair_scores':new,'repair_optimal_actions':best}
  elif c['task']=='compare':g={'original_action':orig,'repaired_action':opt,'cost_reduction':d[orig]['cost']-d[opt]['cost'],'points_sacrificed':d[orig]['points']-d[opt]['points']}
  elif c['task']=='pareto':
   dominated=set()
   for x in a:
    for y in a:
     if x['id']!=y['id'] and y['points']>=x['points'] and y['cost']<=x['cost'] and (y['points'],y['cost'])!=(x['points'],x['cost']):dominated.add(x['id'])
   g={'pareto_actions':sorted(set(d)-dominated),'dominated_actions':sorted(dominated)}
  else:raise ValueError(c['task'])
  assert g==gold[c['case_id']]; assert set(c['output_fields'])==set(g); assert 'gold' not in c
  count+=1
 for r in load('design-'+s+'.jsonl'):
  assert roots.setdefault(r['root_id'],s)==s
  spec=r['reference_design']; edges={(t['state'],t['action']):t for t in spec['transitions']}; assert len(edges)==len(spec['transitions'])
  assert all(t['state'] not in spec['terminal'] for t in edges.values())
  reachable=set(); terminal_paths=[]
  def walk(state,score,cost,seen):
   assert state not in seen, 'reference design unexpectedly cyclic'
   reachable.add(state)
   if state in spec['terminal']:terminal_paths.append((score,cost));return
   options=[e for (k,_),e in edges.items() if k==state];assert options
   for e in options:walk(e['next'],score+e['score_delta'],cost+e['cost_delta'],seen|{state})
  walk(spec['initial'],0,0,set()); assert all(t['state'] in reachable for t in edges.values())
  assert any(a[0]>b[0] and a[1]>b[1] for a in terminal_paths for b in terminal_paths)
  for test in r['test_paths'].values():
   state=spec['initial'];score=cost=0; feedback=[]
   for action in test['actions']:
    e=edges[(state,action)];state=e['next'];score+=e['score_delta'];cost+=e['cost_delta'];feedback.append(e['feedback'])
   assert state in spec['terminal']; assert dict(terminal=state,score=score,cost=cost,feedback=feedback)==test['expected']
  design_count+=1
catalog=load('games.jsonl'); assert len({r['game_id'] for r in catalog})==len(catalog)
assert all(not r['training_eligible'] for r in catalog)
# Tokenizer-independent integrity; these cases do not prove generalization or human persuasion.
receipt={'status':'pass','exact_cases':count,'design_specs':design_count,'reference_trace_checks':2*design_count,'root_counts':dict(collections.Counter(roots.values())),'catalog_entries':len(catalog),'sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(P.glob('*.jsonl'))}}
(P/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n'); print(json.dumps({k:v for k,v in receipt.items() if k!='sha256'},indent=2))
