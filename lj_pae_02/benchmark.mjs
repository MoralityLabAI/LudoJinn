function runBenchmark() {
  const cfg={version:"LJ-PAE-02-v1",gates:10,fitRoots:240,calRoots:240,pilotRoots:360,oodRoots:120,archiveCap:256,depths:[0,3,6,9],budgetFactors:[1,2,4],pilotCaps:[22,34,50],utilityScale:200,specialistExtra:1,minCell:20,minGain:0.01,utilityGate:0.02,successTolerance:0.02};
  const arms=["uniform","shared","specialist","route_terminal","route_cost","route_full_cost","route_role_cost","monolithic"];
  // Families differ in regime prevalence, hint reliability, branching, and role mix.
  // Each known regime's underlying role rule stays stable until the explicit OOD diagnostic.
  const families=[
    {id:"fit_a",regime:25,noise:12,branch:30,roles:[45,35,20]},
    {id:"fit_b",regime:75,noise:24,branch:65,roles:[20,35,45]},
    {id:"cal_c",regime:35,noise:20,branch:45,roles:[30,45,25]},
    {id:"cal_d",regime:65,noise:16,branch:55,roles:[35,20,45]},
    {id:"pilot_e",regime:15,noise:10,branch:25,roles:[50,25,25]},
    {id:"pilot_f",regime:50,noise:22,branch:55,roles:[30,40,30]},
    {id:"pilot_g",regime:85,noise:30,branch:75,roles:[20,30,50]},
    {id:"ood_h",regime:65,noise:22,branch:55,roles:[30,35,35],shift:true}
  ];
  function check(x,m){if(!x)throw Error(m);}
  function hash(x){x=(x^x>>>16)>>>0;x=Math.imul(x,0x7feb352d)>>>0;x=(x^x>>>15)>>>0;x=Math.imul(x,0x846ca68b)>>>0;return(x^x>>>16)>>>0;}
  function rand(seed,k,n){return hash(seed^Math.imul(k+1,0x9e3779b9))%n;}
  function node(root,f,path){
    let h=hash(root^0x1234abcd),dead=false;
    for(const a of path){const s=local(h,f);check(!dead&&(a===s.good||(s.branch&&a===s.decoy)),"invalid prefix");dead=a===s.decoy;h=hash(h^Math.imul(a+1,0x85ebca6b));}
    return {h,dead,...local(h,f)};
  }
  function local(h,f){
    const z=rand(h,0,100)<f.regime?1:0,r=rand(h,1,100);
    const role=r<f.roles[0]?0:r<f.roles[0]+f.roles[1]?1:2;
    const hint=rand(h,2,4),noise=rand(h,3,100)<f.noise;
    const shift=z?(f.shift?(4-role)%4:role):0;
    const good=(hint+shift+(noise?1+rand(h,4,3):0))%4;
    return {z,role,hint,good,decoy:(good+1+rand(h,5,3))%4,branch:rand(h,6,100)<f.branch};
  }
  function obs(root,f,path){const {z,role,hint}=node(root,f,path);return {z,role,hint,depth:path.length};}
  function step(root,f,path,a){
    check(Number.isInteger(a)&&a>=0&&a<4&&path.length<cfg.gates,"legal action");
    const n=node(root,f,path);if(n.dead)return {advance:false,reward:0};
    if(a===n.good)return {advance:true,reward:+(path.length+1===cfg.gates)};
    if(path.length+1<cfg.gates&&n.branch&&a===n.decoy)return {advance:true,reward:0};
    return {advance:false,reward:0};
  }
  function replay(root,f,path){let p=[],reward=0;for(const a of path){const t=step(root,f,p,a);check(t.advance,"invalid replay");p.push(a);reward=t.reward;}return reward;}
  const row=()=>[1,1,1,1];
  const fitShared=Array.from({length:2},()=>Array.from({length:4},row));
  const fitRole=Array.from({length:2},()=>Array.from({length:3},()=>Array.from({length:4},row)));
  function action(o,choices,policy,seed){
    if(policy==="uniform")return choices[rand(seed,0,choices.length)];
    const counts=policy==="specialist"||policy==="monolithic"?fitRole[o.z][o.role][o.hint]:fitShared[o.z][o.hint];
    const max=Math.max(...choices.map(a=>counts[a])),ties=choices.filter(a=>counts[a]===max);
    return ties[rand(seed,0,ties.length)];
  }
  const depthBand=d=>d<=3?0:d<=6?1:2;
  const budgetBand=(d,b)=>b/(cfg.gates-d)<1.8?0:b/(cfg.gates-d)<3.2?1:2;
  const key=(o,b)=>[o.z,o.role,depthBand(o.depth),budgetBand(o.depth,b)].join(":");
  const roleKey=o=>String(o.role);
  const tables={route_terminal:{},route_cost:{},route_full_cost:{},route_role_cost:{}};
  function rollout(root,f,cap,arm,options={}){
    const base=(options.prefix??[]).slice();check(base.length<cfg.gates,"nonterminal prefix");replay(root,f,base);
    let p=base.slice(),spent=0,actions=0,restores=0,extra=0,specCalls=0,first=true,firstAction=-1,firstPolicy="",maxDepth=p.length,success=0,exhausted=false;
    const tried=new Map(),firstPaths={};firstPaths[p.length]=p.slice();
    const startKey=p.join(",");
    function choicesAt(path){const used=tried.get(path.join(","))??new Set();return [0,1,2,3].filter(a=>!used.has(a));}
    function mark(path,a){const k=path.join(",");if(!tried.has(k))tried.set(k,new Set());check(!tried.get(k).has(a),"repeat action");tried.get(k).add(a);}
    // A start or restore is charged. Keep DFS frontier and never cross the supplied prefix.
    if(cap>0){spent++;restores++;}
    while(spent<cap){
      let choices=choicesAt(p);
      if(!choices.length){
        let q=p.slice();
        do{if(q.length===base.length){exhausted=true;break;}q.pop();}while(!choicesAt(q).length);
        if(exhausted)break;
        p=q;spent++;restores++;continue;
      }
      const o=obs(root,f,p),remaining=cap-spent;
      let policy=arm;
      if(arm.startsWith("route_"))policy=tables[arm][arm==="route_role_cost"?roleKey(o):key(o,remaining)]?"specialist":"shared";
      if(first&&options.firstPolicy)policy=options.firstPolicy;
      if(!first&&options.afterPolicy)policy=options.afterPolicy;
      if(policy==="specialist"&&remaining<1+cfg.specialistExtra)policy="shared";
      const seed=hash(root^node(root,f,p).h^Math.imul(choices.length+1,0x27d4eb2d));
      const a=action(o,choices,policy,seed);
      if(first){firstAction=a;firstPolicy=policy;first=false;}
      mark(p,a);spent++;actions++;if(policy==="specialist"){spent+=cfg.specialistExtra;extra+=cfg.specialistExtra;specCalls++;}
      const t=step(root,f,p,a);
      if(t.advance){p=p.concat(a);maxDepth=Math.max(maxDepth,p.length);if(firstPaths[p.length]===undefined)firstPaths[p.length]=p.slice();if(t.reward){success=1;break;}}
      else if(spent<cap){ // terminal failed action; restore the parent snapshot before retry
        spent++;restores++;
      }
    }
    check(spent<=cap&&spent===actions+restores+extra,"budget conservation");
    check(extra===specCalls*cfg.specialistExtra,"specialist charge");
    check(p.slice(0,base.length).join(",")===startKey,"prefix escape");
    check(replay(root,f,p)===success,"terminal reward replay");
    return {success,spent,actions,restores,extra,specCalls,maxDepth,firstAction,firstPolicy,exhausted,path:p,firstPaths};
  }
  const split=(start,n,fs)=>Array.from({length:n},(_,i)=>({root:start+i,f:fs[i%fs.length]}));
  const fit=split(10000,cfg.fitRoots,[0,1]),cal=split(20000,cfg.calRoots,[2,3]),pilot=split(30000,cfg.pilotRoots,[4,5,6]),ood=split(40000,cfg.oodRoots,[7]);
  check(new Set([...fit,...cal,...pilot,...ood].map(x=>x.root)).size===fit.length+cal.length+pilot.length+ood.length,"disjoint roots");
  let fitCost=0,fitSolved=0,labels=0;
  for(const {root,f} of fit){const family=families[f],r=rollout(root,family,cfg.archiveCap,"uniform");fitCost+=r.spent;if(!r.success)continue;fitSolved++;for(let d=0;d<r.path.length;d++){const o=obs(root,family,r.path.slice(0,d)),a=r.path[d];fitShared[o.z][o.hint][a]++;fitRole[o.z][o.role][o.hint][a]++;labels++;}}
  check(labels===fitSolved*cfg.gates,"same fit labels");
  const rows=[];let archiveCost=0,calCostFirst=0,calCostFull=0,eligibleRoots=0;
  const pack=r=>[r.success,r.spent,r.firstAction,r.specCalls,r.maxDepth];
  function unit(r){return cfg.utilityScale*r[0]-r[1];}
  for(const {root,f} of cal){
    const family=families[f],archive=rollout(root,family,cfg.archiveCap,"uniform");archiveCost+=archive.spent;eligibleRoots+=+(archive.success===1);
    for(const d of cfg.depths){
      // use discovered successful-path prefix if search succeeded; otherwise first reached prefix.
      const prefix=archive.success?archive.path.slice(0,d):archive.firstPaths[d];
      if(prefix===undefined||prefix.length!==d)continue;
      const o=obs(root,family,prefix);
      for(const factor of cfg.budgetFactors){
        const cap=factor*(cfg.gates-d)+3,b=cap-1;
        const shared=rollout(root,family,cap,"shared",{prefix});
        const first=rollout(root,family,cap,"shared",{prefix,firstPolicy:"specialist"});
        const full=rollout(root,family,cap,"specialist",{prefix});
        calCostFirst+=shared.spent+first.spent;calCostFull+=full.spent;
        rows.push({root,f,d,cap,z:o.z,role:o.role,k:key(o,b),prefix,shared:pack(shared),first:pack(first),full:pack(full)});
      }
    }
  }
  function trainTable(name,group,delta){
    const buckets={};
    for(const r of rows){const k=group(r);if(!buckets[k])buckets[k]={n:0,roots:new Set(),sum:0};const b=buckets[k];b.n++;b.roots.add(r.root);b.sum+=delta(r);}
    const stat={};for(const [k,b] of Object.entries(buckets)){const mean=b.sum/b.n,route=b.roots.size>=cfg.minCell&&mean>=cfg.minGain;tables[name][k]=route;stat[k]={n:b.n,independentRoots:b.roots.size,mean,route};}
    return stat;
  }
  const stats={
    route_terminal:trainTable("route_terminal",r=>r.k,r=>r.first[0]-r.shared[0]),
    route_cost:trainTable("route_cost",r=>r.k,r=>(unit(r.first)-unit(r.shared))/cfg.utilityScale),
    route_full_cost:trainTable("route_full_cost",r=>r.k,r=>(unit(r.full)-unit(r.shared))/cfg.utilityScale),
    route_role_cost:trainTable("route_role_cost",r=>String(r.role),r=>(unit(r.first)-unit(r.shared))/cfg.utilityScale)
  };
  const resultPack=r=>[r.success,r.spent,r.actions,r.restores,r.extra,r.specCalls,r.maxDepth];
  function evaluate(ids){
    return ids.map(({root,f},i)=>{const cap=cfg.pilotCaps[Math.floor(i/(f===7?1:3))%3];return {root,f,cap,results:arms.map(a=>resultPack(rollout(root,families[f],cap,a)))};});
  }
  const raw=evaluate(pilot),rawOod=evaluate(ood);
  function summarize(rr){return arms.map((arm,i)=>{const xs=rr.map(r=>r.results[i]),solved=xs.reduce((s,x)=>s+x[0],0),cost=xs.reduce((s,x)=>s+x[1],0);return {arm,n:rr.length,solved,rate:solved/rr.length,meanCharged:cost/rr.length,meanUtility:(cfg.utilityScale*solved-cost)/(cfg.utilityScale*rr.length),specCalls:xs.reduce((s,x)=>s+x[5],0),actions:xs.reduce((s,x)=>s+x[2],0),totalCharged:cost};});}
  function compare(rr,i,j){
    const diffs=rr.map(r=>{const a=r.results[i],b=r.results[j];return (unit(a)-unit(b))/cfg.utilityScale;});
    const n=diffs.length,mean=diffs.reduce((s,x)=>s+x,0)/n,se=Math.sqrt(diffs.reduce((s,x)=>s+(x-mean)**2,0)/(n-1)/n);
    const wins=diffs.filter(x=>x>0).length,losses=diffs.filter(x=>x<0).length,m=wins+losses,k=Math.min(wins,losses);
    let t=.5**m,tail=t;for(let q=1;q<=k;q++){t*=(m-q+1)/q;tail+=t;}
    const successDelta=rr.reduce((s,r)=>s+r.results[i][0]-r.results[j][0],0)/n;
    return {candidate:arms[i],control:arms[j],n,meanUtilityDelta:mean,approx95:[mean-1.96*se,mean+1.96*se],successDelta,wins,losses,ties:n-m,exactUtilitySignP:Math.min(1,2*tail),passes:mean>=cfg.utilityGate&&mean-1.96*se>0&&successDelta>=-cfg.successTolerance};
  }
  const summary=summarize(raw),summaryOod=summarize(rawOod);
  const comparisons=[];for(let i=2;i<=7;i++)for(const j of [1,2,7])if(i!==j)comparisons.push(compare(raw,i,j));
  const perFamily=families.slice(4,7).map((f,i)=>({family:f.id,summary:summarize(raw.filter(r=>r.f===i+4))}));
  const perBudget=cfg.pilotCaps.map(cap=>({cap,summary:summarize(raw.filter(r=>r.cap===cap))}));
  const bestStatic=summary[1].meanUtility>=summary[2].meanUtility?1:2;
  const gates=arms.slice(3,7).map((arm,i)=>({arm,vsShared:compare(raw,i+3,1).passes,vsSpecialist:compare(raw,i+3,2).passes,vsBestStatic:compare(raw,i+3,bestStatic).passes,vsMonolithic:compare(raw,i+3,7).passes}));
  const root=90001,f=families[1],r=rollout(root,f,256,"uniform");
  check(r.success===1&&replay(root,f,r.path)===1,"reachable branching fixture");
  let p=[],seen=false;for(let d=0;d<cfg.gates-1;d++){const n=node(root,f,p);if(n.branch){const a=p.concat(n.decoy);check(step(root,f,p,n.decoy).advance,"decoy entry");check([0,1,2,3].every(x=>!step(root,f,a,x).advance),"irreversible dead end");seen=true;break;}p.push(n.good);}check(seen,"decoy fixture");
  check(rollout(root,f,1,"shared").spent===1,"initial restore cost");
  check(rollout(root,f,2,"specialist").extra===0,"insufficient budget fallback");
  check(JSON.stringify(rollout(root,f,50,"route_cost"))===JSON.stringify(rollout(root,f,50,"route_cost")),"repeat");
  check(raw.every(r=>r.results.every(x=>x[1]<=r.cap&&x[1]===x[2]+x[3]+x[4])),"matched budgets");
  return {config:cfg,families,arms,splitRanges:{fit:[10000,10239],cal:[20000,20239],pilot:[30000,30359],ood:[40000,40119]},fit:{roots:fit.length,solved:fitSolved,labels,cost:fitCost,shared:fitShared,role:fitRole},calibration:{roots:cal.length,successfulArchiveRoots:eligibleRoots,archiveCost,calCostFirst,calCostFull,rows,stats},summary,summaryOod,perFamily,perBudget,comparisons,bestStatic:arms[bestStatic],gates,rawColumns:["success","charged","actions","restores","specialistExtra","specialistCalls","maxDepth"],raw,rawOod,checks:["disjoint roots","equal fit labels","valid checkpoint replay","terminal oracle","dead-end fixture","no repeated node action","prefix boundary","initial restore charged","specialist cost and fallback","budget conservation","deterministic rollout"]};
}
const result=runBenchmark();
if(JSON.stringify(result)!==JSON.stringify(runBenchmark()))throw Error('whole benchmark replay mismatch');
console.log(JSON.stringify(result,null,2));
