"""Generate original procedural-rhetoric fixtures. No external assets or API calls."""
import csv, hashlib, json, random, re, collections, pathlib
P = pathlib.Path(__file__).parent
SOURCES = {
 'nelson': 'https://www.kmjn.org/notes/newsgames_of_the_2000s.html',
 'pg': 'https://persuasivegames.com/games/',
 'molle': 'https://molleindustria.org/portfolio/',
 'mit': 'https://ocw.mit.edu/courses/cms-615-games-for-social-change-fall-2013/pages/serious-games/',
 'news': 'https://journalismgames.org/',
 'pope': 'https://dukope.com/',
 'papers': 'https://www.gamesforchange.org/games/papers-please/',
 'waxy': 'https://waxy.org/2011/02/metagames_games_about_games/',
 'barr': 'https://pippinbarr.com/games/',
 'g4c': 'https://www.gamesforchange.org/games/',
 'cow': 'https://ianbogost.com/games/cow_clicker/',
 'ncase': 'https://ncase.me/projects/',
 'rohrer': 'https://github.com/jasonrohrer/jason-rohrer/blob/master/bio.txt',
 'lead': None,
}
def dump(name, data):
    (P/name).write_text(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in data),encoding='utf-8')
def slug(s):return re.sub(r'[^a-z0-9]+','-',s.lower()).strip('-')
rows=[]
for src,creator,year,title,tags,role in csv.reader((l for l in (P/'catalog_seed.psv').read_text().splitlines() if l and not l.startswith('#')),delimiter='|'):
    if role=='exclude':continue
    rows.append(dict(game_id=slug(title),title=title,creator=creator or None,year=int(year) if year else None,source_url=SOURCES[src],source_group=src,scope=role,mechanism_hypotheses=tags.split(';'),evidence_status='discovery_lead' if src=='lead' else 'catalog_listed_not_playtested',rights_status='unknown_do_not_ingest_game_assets',training_eligible=False,actual_effect_on_players='unmeasured'))
assert len({r['game_id'] for r in rows})==len(rows)
dump('games.jsonl',rows)
# Each root defines a fictional setting with an independently held-out skin. All three splits use the same task family.
# Two numerical outcome fields measure a visible target and a hidden cost. The rules are deliberately specified,
# not recovered from the catalog. Repair rewards the same task score minus an explicitly disclosed cost.
worlds = {
 'train': [('clockwork-library','cataloging books','misfiled books'),('moss-market','selling baskets','spoiled baskets'),('moon-mail','delivering parcels','lost parcels'),('lantern-inn','booking rooms','unready rooms'),('ink-factory','printing labels','wasted ink'),('copper-garden','harvesting herbs','damaged plants'),('cloud-kitchen','serving soup','cold meals'),('pebble-ferry','transporting crates','damaged crates'),('quartz-museum','counting visitors','damaged exhibits'),('paper-theater','selling tickets','unseated visitors'),('plum-workshop','making cups','cracked cups'),('bell-tower','ringing bells','missed signals')],
 'dev': [('saffron-bakery','selling loaves','burned loaves'),('silver-aquarium','cleaning tanks','stressed fish'),('kite-depot','dispatching kites','torn kites'),('spruce-station','dispatching carts','delayed carts')],
 'heldout': [('crystal-orchard','packing fruit','bruised fruit'),('maple-clinic','scheduling fictional care visits','unserved visits'),('opal-arcade','repairing cabinets','broken cabinets'),('willow-mill','grinding grain','wasted grain'),('cinder-archive','sorting scrolls','lost scrolls'),('ribbon-post','sorting letters','misdelivered letters'),('lichen-hotel','cleaning rooms','unfinished rooms'),('amber-pottery','firing tiles','shattered tiles')],
}
# 4 types of authored exercises per root, each with four fresh numerical cases. Independent seeds, no API spend.
# The names describe task contracts, not distinct learned mechanisms.
fixtures=[]
for split, roots in worlds.items():
 for root,activity,cost in roots:
  for i in range(16):
   rng=random.Random(int(hashlib.sha256(f'{root}:{i}:v1'.encode()).hexdigest()[:16],16))
   # Deliberately ensure the original reward's unique optimum has strictly more cost than the repair's.
   actions=[{'id':'A','points':rng.randint(4,7),'cost':0}, {'id':'B','points':rng.randint(8,12),'cost':rng.randint(1,3)}, {'id':'C','points':rng.randint(13,18),'cost':rng.randint(5,9)}]
   penalty=rng.randint(4,7)
   rng.shuffle(actions)
   scores={a['id']:a['points'] for a in actions}
   repaired={a['id']:a['points']-penalty*a['cost'] for a in actions}
   old=max(scores,key=scores.get)
   best=sorted(k for k,v in repaired.items() if v==max(repaired.values()))
   opt=min(best)
   losses={a['id']:a['cost'] for a in actions}
   # A unique repair optimum is guaranteed to have lower cost than C, even if a tie occurs between A/B.
   assert old=='C' and 'C' not in best and losses[opt]<losses[old]
   task=['audit','counterfactual','compare','pareto'][i%4]
   if task=='audit':
    gold={'score_optimal_action':old,'cost_at_optimum':losses[old]}
    instruction='Find the unique score-maximizing action and its cost.'
   elif task=='counterfactual':
    gold={'repair_scores':repaired,'repair_optimal_actions':best}
    instruction='Compute each repaired score and list every maximizing action in lexicographic order.'
   elif task=='compare':
    gold={'original_action':old,'repaired_action':opt,'cost_reduction':losses[old]-losses[opt],'points_sacrificed':scores[old]-scores[opt]}
    instruction='Compare the old unique optimum with the repaired optimum (break ties lexicographically). Report costs avoided and points sacrificed.'
   else:
    # Add a transparent fourth option for the Pareto task, strictly dominated by B.
    b=next(a for a in actions if a['id']=='B')
    actions.append({'id':'D','points':b['points']-1,'cost':b['cost']+1})
    frontier=sorted(a['id'] for a in actions if not any((z['points']>=a['points'] and z['cost']<=a['cost'] and (z['points']>a['points'] or z['cost']<a['cost'])) for z in actions))
    gold={'pareto_actions':frontier,'dominated_actions':sorted(a['id'] for a in actions if a['id'] not in frontier)}
    instruction='Maximize points and minimize cost. List the Pareto frontier and dominated actions, both lexicographically.'
   inputs={'world':root,'activity':activity,'cost_meaning':cost,'actions':actions,'original_rule':'maximize points','repair_rule':f'maximize points - {penalty} * cost','penalty':penalty,'task':task}
   fixtures.append(dict(case_id=f'pr-v1-{root}-{i:02}',root_id=root,split=split,task=task,source='original_synthetic',skill='persuasion',brief=f'In a fictional game about {activity}, the score rewards throughput and the cost counts {cost}. {instruction} Return JSON only.',inputs=inputs,output_fields=list(gold),gold=gold))
assert len({x['case_id'] for x in fixtures})==len(fixtures)
for split in worlds:
 cases=[x for x in fixtures if x['split']==split]
 # holdout/dev answer keys separated from prompt data
 dump(split+'.jsonl',[{k:v for k,v in x.items() if k!='gold'} for x in cases])
 dump(split+'-gold.jsonl',[{'case_id':x['case_id'],'gold':x['gold']} for x in cases])
 if split=='train':
  dump('train-sft.jsonl',[{'case_id':x['case_id'],'messages':[{'role':'user','content':x['brief']+'\n'+json.dumps(x['inputs'],sort_keys=True)+'\nOutput fields: '+', '.join(x['output_fields'])},{'role':'assistant','content':json.dumps(x['gold'],sort_keys=True)}]} for x in cases])
manifest={'version':'pr-v1','catalog_count':len(rows),'catalog_status':dict(collections.Counter(r['evidence_status'] for r in rows)),'catalog_scope':dict(collections.Counter(r['scope'] for r in rows)),'catalog_source_counts':dict(collections.Counter(r['source_group'] for r in rows)),'fixture_counts':dict(collections.Counter(x['split'] for x in fixtures)),'roots':{k:len(v) for k,v in worlds.items()},'split_limit':'New fictional worlds; same task templates; not independent evidence of satire generation or human persuasion.','source_urls':SOURCES}
(P/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
print(json.dumps(manifest,indent=2))
