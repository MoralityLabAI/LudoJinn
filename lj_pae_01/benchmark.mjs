function runBenchmark() {
  const cfg={version:"LJ-PAE-01-v1",gates:10,actions:4,roles:3,fitRoots:128,routeRoots:128,pilotRoots:256,fitCap:96,routeArchiveCap:96,routeCap:12,pilotCap:36,noiseNumerator:1,noiseDenominator:5,routeGain:0.02,adapterGatePp:5,routeGatePp:3};
  const arms=["A_independent","B_checkpoint","C_local_memory","D_shared_fit","E_specialist_residual","F_routed_residual"];
  function check(ok,msg){if(!ok)throw Error(msg);}
  function hash(x){x=(x^x>>>16)>>>0;x=Math.imul(x,0x7feb352d)>>>0;x=(x^x>>>15)>>>0;x=Math.imul(x,0x846ca68b)>>>0;return (x^x>>>16)>>>0;}
  function rng(seed){let x=seed>>>0;return n=>{x=(x+0x9e3779b9)>>>0;return hash(x)%n;};}
  function world(root){const r=rng(hash(root^0x736f6d65));return Array.from({length:cfg.gates},()=>{const role=r(3),hint=r(4),noisy=r(cfg.noiseDenominator)<cfg.noiseNumerator;return {role,hint,answer:(hint+role+(noisy?1+r(3):0))%4};});}
  function obs(w,depth){const {role,hint}=w[depth];return {role,hint};}
  function transition(w,depth,a){check(Number.isInteger(a)&&a>=0&&a<4,"action range");if(a!==w[depth].answer)return {depth,terminal:true,reward:0};return {depth:depth+1,terminal:depth+1===w.length,reward:+(depth+1===w.length)};}
  function replay(w,path){let depth=0;for(const a of path){check(depth<w.length,"past terminal");const t=transition(w,depth,a);check(t.depth===depth+1,"invalid checkpoint path");depth=t.depth;}return depth;}
  function fit(traces){const shared=Array.from({length:4},()=>[1,1,1,1]);const byRole=Array.from({length:3},()=>Array.from({length:4},()=>[1,1,1,1]));let labels=0;
    for(const {root,path} of traces){const w=world(root);check(replay(w,path)===w.length,"fit requires terminal success");path.forEach((a,i)=>{const {role,hint}=obs(w,i);shared[hint][a]++;byRole[role][hint][a]++;labels++;});}
    const residual=byRole.map((role)=>role.map((row,hint)=>row.map((count,a)=>Math.log(count/row.reduce((s,x)=>s+x,0))-Math.log(shared[hint][a]/shared[hint].reduce((s,x)=>s+x,0)))));
    return {shared,byRole,residual,labels};}
  function select(o,choices,policy,model,random){if(policy==="uniform")return choices[random(choices.length)];
    check(model!==null,"missing fitted model");
    const counts=model.shared[o.hint],total=counts.reduce((s,x)=>s+x,0);
    const score=a=>Math.log(counts[a]/total)+(policy==="specialist"?model.residual[o.role][o.hint][a]:0);
    let best=-Infinity,ties=[];for(const a of choices){const s=score(a);if(s>best+1e-12){best=s;ties=[a];}else if(Math.abs(s-best)<=1e-12)ties.push(a);}
    return ties[random(ties.length)];}
  function rollout(root,arm,cap,model=null,route=[false,false,false],options={}){
    const w=world(root),random=rng(options.seed??hash(root^0x3c6ef372));
    const checkpoint=arm!=="A_independent",memory=!["A_independent","B_checkpoint"].includes(arm);
    let archive=(options.prefix??[]).slice(),active=null,spent=0,actions=0,restores=0,failures=0,first=true,firstAction=null;
    check(replay(w,archive)<w.length,"initial checkpoint is terminal");
    const tried=Array.from({length:w.length},()=>new Set());
    while(spent<cap){
      if(active===null){active=checkpoint?archive.slice():[];check(replay(w,active)===active.length,"checkpoint replay");spent++;restores++;continue;}
      const depth=active.length,o=obs(w,depth);
      let choices=[0,1,2,3];if(memory)choices=choices.filter(a=>!tried[depth].has(a));
      check(choices.length>0,"all actions rejected");
      let policy=arm==="D_shared_fit"?"shared":arm==="E_specialist_residual"?"specialist":arm==="F_routed_residual"?(route[o.role]?"specialist":"shared"):"uniform";
      if(first&&options.firstPolicy)policy=options.firstPolicy;
      const a=select(o,choices,policy,model,random);if(first){firstAction=a;first=false;}
      const t=transition(w,depth,a);actions++;spent++;
      if(t.depth===depth+1){active.push(a);if(active.length>archive.length)archive=active.slice();if(t.reward===1){check(replay(w,active)===w.length,"terminal reward oracle");return {success:1,depth:w.length,spent,actions,restores,failures,path:active.slice(),firstAction};}}
      else {if(memory){check(!tried[depth].has(a),"repeated rejected action");tried[depth].add(a);}failures++;active=null;}
    }
    check(spent===cap&&actions+restores===spent,"budget accounting");
    return {success:0,depth:archive.length,spent,actions,restores,failures,path:archive.slice(),firstAction};
  }
  const fitIds=Array.from({length:cfg.fitRoots},(_,i)=>1000+i);
  const routeIds=Array.from({length:cfg.routeRoots},(_,i)=>2000+i);
  const pilotIds=Array.from({length:cfg.pilotRoots},(_,i)=>3000+i);
  check(new Set([...fitIds,...routeIds,...pilotIds]).size===fitIds.length+routeIds.length+pilotIds.length,"disjoint splits");
  const fitRuns=fitIds.map(root=>({root,...rollout(root,arms[1],cfg.fitCap)}));
  const fitSuccess=fitRuns.filter(r=>r.success);
  const model=fit(fitSuccess);
  check(model.labels===fitSuccess.length*cfg.gates,"label count");
  const calibration=[];let archiveCost=0,pairCost=0;
  for(const root of routeIds){
    const a=rollout(root,arms[1],cfg.routeArchiveCap);archiveCost+=a.spent;
    if(a.depth<5)continue;
    const depth=Math.min(a.depth,cfg.gates-1),prefix=a.path.slice(0,depth),role=obs(world(root),depth).role,seed=hash(root^0xdeadbeef);
    const shared=rollout(root,arms[3],cfg.routeCap,model,[],{prefix,seed,firstPolicy:"shared"});
    const specialist=rollout(root,arms[3],cfg.routeCap,model,[],{prefix,seed,firstPolicy:"specialist"});
    pairCost+=shared.spent+specialist.spent;
    calibration.push({root,depth,role,shared:shared.success,specialist:specialist.success,sharedAction:shared.firstAction,specialistAction:specialist.firstAction,sharedSpent:shared.spent,specialistSpent:specialist.spent});
  }
  const routeStats=Array.from({length:3},(_,role)=>{const rows=calibration.filter(x=>x.role===role);const wins=rows.filter(x=>x.specialist>x.shared).length,losses=rows.filter(x=>x.specialist<x.shared).length;return {role,n:rows.length,wins,losses,ties:rows.length-wins-losses,meanGain:rows.length?(wins-losses)/rows.length:0,route:rows.length>=20&&(wins-losses)/rows.length>=cfg.routeGain};});
  const route=routeStats.map(x=>x.route);
  const raw=pilotIds.map(root=>({root,results:arms.map(arm=>{const r=rollout(root,arm,cfg.pilotCap,model,route);check(r.spent<=cfg.pilotCap&&r.spent===r.actions+r.restores,"pilot budget");check(r.success===+(r.depth===cfg.gates),"reward iff goal");check(replay(world(root),r.path)===r.depth,"pilot path");return [r.success,r.depth,r.spent,r.actions,r.restores,r.failures];})}));
  const summary=arms.map((arm,i)=>{const rows=raw.map(r=>r.results[i]);const solved=rows.reduce((s,x)=>s+x[0],0),cost=rows.reduce((s,x)=>s+x[2],0);return {arm,solved,n:rows.length,rate:solved/rows.length,meanDepth:rows.reduce((s,x)=>s+x[1],0)/rows.length,meanCharged:cost/rows.length,actions:rows.reduce((s,x)=>s+x[3],0),restores:rows.reduce((s,x)=>s+x[4],0),totalCharged:cost,meanChargedOnSuccess:solved?rows.filter(x=>x[0]).reduce((s,x)=>s+x[2],0)/solved:null};});
  function pair(i,j){let wins=0,losses=0;for(const r of raw){const d=r.results[i][0]-r.results[j][0];wins+=+(d>0);losses+=+(d<0);}
    const n=wins+losses,k=Math.min(wins,losses);let term=Math.pow(.5,n),tail=term;for(let t=1;t<=k;t++){term*= (n-t+1)/t;tail+=term;}
    return {candidate:arms[i],control:arms[j],wins,losses,ties:raw.length-n,deltaPp:100*(wins-losses)/raw.length,exactPairedP:Math.min(1,2*tail)};}
  const comparisons=[pair(1,0),pair(2,1),pair(3,2),pair(4,3),pair(5,4),pair(5,3)];
  const gates={specialist:comparisons[3].deltaPp>=cfg.adapterGatePp&&comparisons[3].exactPairedP<=.05,routing:comparisons[4].deltaPp>=cfg.routeGatePp&&comparisons[4].exactPairedP<=.05};
  const fixture=world(9),correct=fixture.map(x=>x.answer);
  check(JSON.stringify(world(9))===JSON.stringify(fixture),"world determinism");
  check(replay(fixture,correct)===cfg.gates,"full path replay");
  let rejected=false;try{replay(fixture,[(correct[0]+1)%4]);}catch(e){rejected=true;}check(rejected,"bad checkpoint accepted");
  for(let d=0;d<fixture.length;d++){check(transition(fixture,d,correct[d]).reward===+(d===fixture.length-1),"sparse reward");check(transition(fixture,d,(correct[d]+1)%4).reward===0,"wrong action reward");}
  check(rollout(9,arms[1],1).spent===1,"restore charged");check(pair(0,0).exactPairedP===1,"paired tie p");
  check(JSON.stringify(rollout(3000,arms[5],36,model,route))===JSON.stringify(rollout(3000,arms[5],36,model,route)),"rollout determinism");
  return {config:cfg,arms,splitRanges:{fit:[1000,1127],route:[2000,2127],pilot:[3000,3255]},fit:{solved:fitSuccess.length,roots:fitRuns.length,labels:model.labels,charged:fitRuns.reduce((s,r)=>s+r.spent,0),sharedCounts:model.shared,roleCounts:model.byRole,logitResidual:model.residual},calibration:{archiveCharged:archiveCost,pairCharged:pairCost,eligible:calibration.length,routeStats,rows:calibration},summary,comparisons,gates,rawColumns:["success","maxDepth","charged","actions","restores","failures"],raw,checks:{splitDisjoint:true,terminalOnlyReward:true,validCheckpointReplay:true,badCheckpointRejected:true,matchedBudgetCap:true,rejectedActionMemory:true,determinism:true,pairedTestTie:true}};
}

const receipt = runBenchmark();
if (JSON.stringify(receipt) !== JSON.stringify(runBenchmark())) throw Error('whole benchmark repeat mismatch');
console.log(JSON.stringify(receipt, null, 2));
