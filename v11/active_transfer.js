// V11: finite hypothesis-set transfer with active disambiguation and abstention.
// Synthetic algorithmic benchmark; no biological neuron simulation.
const experiment=function experiment(){
  const seeds=[17021,27183,31415,42101,59123], sizes=[24,36,48], budgets=[0,1,2,3,4];
  const range=n=>Array.from({length:n},(_,i)=>i), perms=[[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];
  const paths=[];function extend(p){if(p.length)paths.push(p);if(p.length<4)for(let j=0;j<3;j++)extend([...p,j])}extend([]);
  function apply(g,path,x,p=[0,1,2]){for(const j of path)x=g[p[j]][x];return x}
  function entropy(cs){const n=cs.reduce((a,x)=>a+x,0);return cs.reduce((a,c)=>c?a-(c/n)*Math.log2(c/n):a,0)}
  function histogram(hyp,x,n){const counts=Array(n).fill(0);for(const h of hyp)counts[h.pred[x]]++;return counts}
  const results={},raw=[];
  for(const mode of ["ambiguous","shifted","out_of_library"]){
    results[mode]=Object.fromEntries(budgets.map(b=>[b,{correct:0,wrong:0,abstain:0,forced_correct:0,queries:0,episodes:0,consistent:0,calibration_observations:0}]));
  }
  for(const seed of seeds){
    let state=seed;const rand=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296};
    const shuffle=a=>{a=[...a];for(let i=a.length-1;i>0;i--){const j=Math.floor(rand()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a};
    function cycle(n){const a=shuffle(range(n)),r=Array(n);for(let j=0;j<n;j++)r[a[j]]=a[(j+1)%n];return r}
    function pair(n){const a=shuffle(range(n)),r=range(n);for(let j=0;j<n-1;j+=2){r[a[j]]=a[j+1];r[a[j+1]]=a[j]}return r}
    function merge(n){const a=shuffle(range(n)),r=range(n),k=Math.floor(n/3);for(let j=k;j<n;j++)r[a[j]]=a[Math.floor(rand()*k)];return r}
    const source=[12,14,18].map(n=>[cycle(n),pair(n),merge(n)]);
    const tasks=shuffle(paths.filter(p=>p.length>=2)).slice(0,32);
    for(let task=0;task<tasks.length;task++){
      const hidden=tasks[task],demos=[];
      for(const g of source)for(const x of shuffle(range(g[0].length)).slice(0,8))demos.push({g,x,y:apply(g,hidden,x)});
      const candidates=paths.filter(p=>demos.every(e=>apply(e.g,p,e.x)===e.y));
      if(!candidates.length)throw Error("source program missing");
      for(const mode of Object.keys(results))for(const n of sizes){
        const g0=mode==="shifted"?[cycle(n),pair(n),merge(n)]:[cycle(n),cycle(n),cycle(n)],order=shuffle(range(3)),g=order.map(j=>g0[j]),truthPerm=range(3).map(j=>order.indexOf(j));
        // OOD only: target task changes meaning for an externally unobserved predicate.
        const truth=x=>mode==="out_of_library"&&x%3===0?apply(g,[...hidden,1,0],x,truthPerm):apply(g,hidden,x,truthPerm);
        const ids=shuffle(range(n)),support=ids.slice(0,Math.floor(n/2)),test=ids.slice(Math.floor(n/2));
        let hyp=[];for(const p of candidates)for(const m of perms)hyp.push({p,m,pred:range(n).map(x=>apply(g,p,x,m))});
        const remaining=[...support], history=[],rows=[];
        for(const budget of budgets){
          if(budget>0&&hyp.length&&remaining.length){
            let x=remaining[0],best=-1;for(const z of remaining){const e=entropy(histogram(hyp,z,n));if(e>best){best=e;x=z}}
            // No need to ask if all hypotheses predict the same thing on support.
            if(best>1e-12){const y=truth(x);remaining.splice(remaining.indexOf(x),1);history.push([x,y]);hyp=hyp.filter(h=>h.pred[x]===y)}
          }
          const m=results[mode][budget];let correct=0,wrong=0,abstain=0,forced=0;
          for(const x of test){const c=histogram(hyp,x,n);const pred=c.indexOf(Math.max(...c));const unique=c.filter(v=>v>0).length===1;
            forced+=pred===truth(x)&&hyp.length>0;if(!hyp.length||!unique)abstain++;else if(pred===truth(x))correct++;else wrong++;}
          Object.assign(m,{correct:m.correct+correct,wrong:m.wrong+wrong,abstain:m.abstain+abstain,forced_correct:m.forced_correct+forced,queries:m.queries+test.length,episodes:m.episodes+1,consistent:m.consistent+(hyp.length>0),calibration_observations:m.calibration_observations+history.length});
          rows.push({budget,remaining:hyp.length,calibration:history.length,correct,wrong,abstain,forced});
        }
        raw.push({seed,task,mode,n,hidden,candidates:candidates.length,history,rows});
      }
    }
  }
  return{seeds,sizes,budgets,candidate_programs:paths.length,source_tasks_per_seed:32,results,raw};
};
console.log(JSON.stringify(experiment(),null,2));
