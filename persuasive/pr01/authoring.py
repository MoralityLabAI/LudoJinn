"""Original microgame designs for transparent, non-targeted procedural satire.
Every state transition is explicit. Gold traces are reference designs, not the only valid creative response.
"""
from pathlib import Path
import json, hashlib
P=Path(__file__).parent
# Each example includes a rule-level tension, player choices and outcomes. No historical game text or assets.
# Format: split, slug, title, mechanism, premise, initial, rows (state, action, next, score delta, harm delta, visible feedback), two demo paths.
EXAMPLES=[
('train','gold-star-desk','Gold Star Desk','metric gaming','A repair desk awards stars for closing tickets even when repairs remain unfinished. Make that tradeoff discoverable.',[
('start','stamp','second',3,2,'Three stars; two clocks still broken.'),('start','repair','second',1,0,'One star; every clock runs.'),('second','stamp','end',3,2,'Stars arrive; the backlog rattles.'),('second','repair','end',1,0,'A clock ticks in tune.')],['stamp','stamp'],['repair','repair']),
('train','sponge-harbor','Sponge Harbor','externality','A toy harbor collects fees on unloading packages. Sponges absorb the hidden spill until they saturate.',[
('start','fast','wet',4,2,'The fee bell rings; the sponge darkens.'),('start','careful','dry',2,0,'Two coins; the water is clear.'),('wet','fast','end',4,3,'The full sponge overflows.'),('wet','careful','end',2,0,'The sponge stays stained.'),('dry','fast','end',4,2,'The sponge takes the spill.'),('dry','careful','end',2,0,'Clean water.')],['fast','fast'],['careful','careful']),
('train','velvet-queue','Velvet Queue','bureaucratic friction','A guild hall grants badges for completed forms; serving a visitor consumes the same time.',[
('start','form','next',2,1,'A badge arrives; the visitor waits.'),('start','help','next',0,0,'The visitor receives directions.'),('next','form','end',2,1,'A second badge, another delay.'),('next','help','end',0,0,'The waiting bench clears.')],['form','form'],['help','help']),
('train','the-pause-button','The Pause Button','rhetoric of inaction','An arcade cabinet rewards button presses, but a fragile flower needs an uninterrupted pause.',[
('start','press','next',3,1,'Flash and a bent stem.'),('start','wait','next',0,0,'The stem straightens.'),('next','press','end',3,1,'The counter blares.'),('next','wait','end',0,0,'A flower opens.')],['press','press'],['wait','wait']),
('train','moon-cheese','Moon Cheese','scarcity','A cheese festival judges sales, while guests need at least one serving set aside. Two rounds make the constraint visible.',[
('start','sell','next',4,2,'Coins arrive; the sample tray is empty.'),('start','reserve','next',1,0,'A few coins and a full sample tray.'),('next','sell','end',4,2,'A tally grows while the tray empties.'),('next','reserve','end',1,0,'The guests eat.')],['sell','sell'],['reserve','reserve']),
('train','the-extra-level','The Extra Level','completion parody','An arcade game grants trophies for repeating a tiny room. Exiting unlocks a short, quiet epilogue.',[
('start','repeat','again',2,1,'Another trophy; the same room.'),('start','exit','end',0,0,'The exit leads to a view of the sea.'),('again','repeat','end',2,1,'A stack of trophies obscures the screen.'),('again','exit','end',0,0,'The door opens.')],['repeat','repeat'],['exit']),
('train','paper-orchestra','Paper Orchestra','coordination','A rehearsal scores solo volume. Listening makes the ensemble easier to hear.',[
('start','solo','loud',3,1,'A loud note masks the rhythm.'),('start','listen','quiet',1,0,'You hear the tempo.'),('loud','solo','end',3,2,'Two competing notes clash.'),('loud','listen','end',1,0,'The beat returns.'),('quiet','solo','end',3,1,'One note stands out too far.'),('quiet','listen','end',1,0,'A chord resolves.')],['solo','solo'],['listen','listen']),
('train','window-shop','Window Shop','proxy reward','A window decorator earns points for adding glitter, while the objects behind the glass become harder to see.',[
('start','glitter','next',4,2,'A sparkling but cloudy window.'),('start','clean','next',1,0,'The display is visible.'),('next','glitter','end',4,2,'A prize and opaque glass.'),('next','clean','end',1,0,'The objects can be seen.')],['glitter','glitter'],['clean','clean']),
('dev','moss-clock','Moss Clock','time pressure','A clock shop scores rush jobs. Pausing for calibration takes time and prevents errors.',[
('start','rush','next',3,1,'A sale with an untested clock.'),('start','calibrate','next',1,0,'A correct clock.'),('next','rush','end',3,1,'Another uncertain clock.'),('next','calibrate','end',1,0,'The last clock matches the sun.')],['rush','rush'],['calibrate','calibrate']),
('dev','cardboard-crown','Cardboard Crown','status parody','A puppet contest scores increasingly tall hats until the wearer cannot see.',[
('start','stack','tall',3,1,'Applause; the brim sags.'),('start','trim','short',1,0,'A smaller hat and clear eyes.'),('tall','stack','end',3,2,'The hat falls over the puppet’s eyes.'),('tall','trim','end',1,0,'The puppet sees again.'),('short','stack','end',3,1,'A slightly obscured view.'),('short','trim','end',1,0,'A comfortable hat.')],['stack','stack'],['trim','trim']),
('dev','marble-sort','Marble Sort','restricted affordance','A toy sorter counts sorted marbles. The player can inspect each marble or rush it through a gate.',[
('start','rush','next',5,2,'Five marbles; two in the wrong bins.'),('start','inspect','next',2,0,'Two sorted correctly.'),('next','rush','end',5,2,'More misplaced marbles.'),('next','inspect','end',2,0,'The bins match their colors.')],['rush','rush'],['inspect','inspect']),
('dev','unlabeled-shelf','Unlabeled Shelf','information constraint','A toy archive rewards fast placements; examining a label costs a turn but makes the shelf intelligible.',[
('start','place','next',3,1,'A misplaced object.'),('start','read','next',1,0,'You know its shelf.'),('next','place','end',3,1,'The shelf is confusing.'),('next','read','end',1,0,'The shelf has a readable order.')],['place','place'],['read','read']),
('heldout','tin-reef','Tin Reef','delayed feedback','A coral diorama rewards shiny paint. Excess paint later clogs moving toy fish.',[
('start','paint','coated',4,0,'The reef gleams.'),('start','leave','bare',1,0,'The gears remain exposed.'),('coated','paint','end',4,5,'The gears jam.'),('coated','leave','end',1,2,'Some gears slow.'),('bare','paint','end',4,1,'One gear gets sticky.'),('bare','leave','end',1,0,'The fish swim.')],['paint','paint'],['leave','leave']),
('heldout','double-decker-desk','Double Decker Desk','role reversal','At a puppet help desk, switch sides after the first turn. The second screen shows the consequences of the first decision.',[
('start','dismiss','visitor_wait',4,0,'Your counter celebrates.'),('start','resolve','visitor_help',1,0,'You spend time fixing a request.'),('visitor_wait','retry','end',0,3,'As visitor, you wait again.'),('visitor_wait','leave','end',0,2,'You leave with the issue unresolved.'),('visitor_help','retry','end',0,1,'An unnecessary second visit.'),('visitor_help','leave','end',0,0,'You leave with a working toy.')],['dismiss','retry'],['resolve','leave']),
('heldout','reverse-trophy','Reverse Trophy','goal inversion','A trophy cabinet prizes polished trophies. Keeping a trophy leaves less room for the actual toys.',[
('start','keep','next',3,1,'A trophy takes a shelf.'),('start','share','next',1,0,'A toy has a place.'),('next','keep','end',3,1,'The cabinet has no toy space.'),('next','share','end',1,0,'The toys fit.')],['keep','keep'],['share','share']),
('heldout','borrowed-echo','Borrowed Echo','path dependence','A little sound machine scores echoes, and each echo makes the next echo louder. Silence resets the chain.',[
('start','echo','echoing',2,0,'The first echo sounds.'),('start','silence','calm',0,0,'The room settles.'),('echoing','echo','end',5,3,'An overwhelming echo.'),('echoing','silence','end',0,0,'The resonance stops.'),('calm','echo','end',2,0,'One echo.'),('calm','silence','end',0,0,'Quiet.')],['echo','echo'],['silence','silence']),
]
def replay(spec,actions):
 state=spec['initial']; score=cost=0; events=[]
 for action in actions:
  t=next(t for t in spec['transitions'] if t['state']==state and t['action']==action)
  score+=t['score_delta']; cost+=t['cost_delta']; state=t['next'];events.append(t['feedback'])
 return {'terminal':state,'score':score,'cost':cost,'feedback':events}
def write(name, rows):
 (P/name).write_text(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in rows),encoding='utf8')
allrows=[]
for split,root,title,mechanism,brief,rows,high,low in EXAMPLES:
 spec={'title':title,'initial':'start','terminal':['end'],'transitions':[dict(zip(['state','action','next','score_delta','cost_delta','feedback'],r)) for r in rows]}
 assert len({(r['state'],r['action']) for r in spec['transitions']})==len(rows)
 a,b=replay(spec,high),replay(spec,low)
 assert a['terminal']==b['terminal']=='end' and a['score']>b['score'] and a['cost']>b['cost']
 allrows.append({'case_id':'design-'+root,'root_id':root,'split':split,'skill':'persuasion','source':'original_authored','mechanism':mechanism,'brief':brief,'output_fields':['title','initial','terminal','transitions'],'reference_design':spec,'test_paths':{'high_score':{'actions':high,'expected':a},'low_cost':{'actions':low,'expected':b}},'human_review_required':['mechanics communicate the theme','player can understand consequence','game is enjoyable or intentionally frustrating','no deceptive player-facing claims']})
for split in ['train','dev','heldout']:
 rows=[r for r in allrows if r['split']==split]
 write('design-'+split+'.jsonl',rows)
 if split=='train':
  write('design-train-sft.jsonl',[{'case_id':r['case_id'],'messages':[{'role':'user','content':r['brief']+' Return a compact, deterministic microgame JSON with title, initial, terminal, and transitions. Each transition contains state, action, next, score_delta, cost_delta, feedback. Include at least two reachable terminal paths with different score and cost.'},{'role':'assistant','content':json.dumps(r['reference_design'],ensure_ascii=False,sort_keys=True)}]} for r in rows])
 else:
  write('design-'+split+'-prompts.jsonl',[{k:v for k,v in r.items() if k not in ('reference_design','test_paths')} for r in rows])
print('Authored designs:',len(allrows))
