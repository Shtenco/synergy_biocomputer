// V10 structural analogical transfer. Synthetic graph program induction, not a physical neural implementation.
const experiment=function experiment(){
 let state=17021>>>0;function rand(){state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296}
 function shuffle(a){a=[...a];for(let i=a.length-1;i>0;i--){let j=Math.floor(rand()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
 const perms=[[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]],range=n=>Array.from({length:n},(_,i)=>i);
 function cyclic(n,shifted){const a=shuffle(range(n)),r=Array(n);const split=shifted?Math.floor(n/2):n;for(const sub of [a.slice(0,split),a.slice(split)])for(let i=0;i<sub.length;i++)r[sub[i]]=sub[(i+1)%sub.length];return r}
 function pair(n,shifted){let a=shuffle(range(n)),r=range(n);const lim=shifted?n-2*Math.floor(n/8):n;for(let i=0;i<lim-1;i+=2){r[a[i]]=a[i+1];r[a[i+1]]=a[i]}return r}
 function merge(n,shifted){let a=shuffle(range(n)),r=range(n);const k=Math.max(2,Math.floor(n*(shifted?.5:.33)));const hubs=a.slice(0,k);for(let i=k;i<n;i++)r[a[i]]=hubs[Math.floor(rand()*k)];return r}
 function make(n,variant,permute){const shift=variant==="shifted",rel=variant==="ambiguous"?[cyclic(n,false),cyclic(n,false),cyclic(n,false)]:[cyclic(n,shift),pair(n,shift),merge(n,shift)];const order=permute?shuffle([0,1,2]):[0,1,2];return{r:order.map(i=>rel[i]),order,n}}
 function signature(r){let n=r.length,f=0,two=0,idem=0;for(let i=0;i<n;i++){f+=r[i]===i;two+=r[r[i]]===i;idem+=r[r[i]]===r[i]}return[f/n,two/n,idem/n,new Set(r).size/n]}
 function distance(a,b){return a.reduce((s,x,i)=>s+(x-b[i])**2,0)}
 function align(source,target){const sig=target.r.map(signature);return perms.map(p=>({p,c:p.reduce((s,j,i)=>s+distance(source[i],sig[j]),0)})).sort((a,b)=>a.c-b.c)[0].p}
 function apply(g,path,x,p=[0,1,2]){for(const i of path)x=g.r[p[i]][x];return x}
 const paths=[];function extend(a){if(a.length)paths.push(a);if(a.length<4)for(let j=0;j<3;j++)extend([...a,j])}extend([]);
 const source=[make(12,"base",false),make(14,"base",false),make(18,"base",false)],sig=[0,1,2].map(i=>signature(source[0].r[i]).map((_,j)=>source.reduce((s,g)=>s+signature(g.r[i])[j],0)/source.length));
 const tasks=shuffle(paths.filter(p=>p.length>=2)).slice(0,64);
 const cases=[];let out={};
 for(const variant of ["new_graphs","shifted_structure","ambiguous"]){out[variant]={tasks:0,queries:0,aligned_correct:0,unmapped_correct:0,shuffled_alignment_correct:0,one_step_correct:0,aligned_exact_tasks:0,alignment_graphs:0,correct_alignments:0}}
 for(let t=0;t<tasks.length;t++){
  const hidden=tasks[t],examples=[];for(let s=0;s<source.length;s++)for(const x of shuffle(range(source[s].n)).slice(0,8))examples.push({s,x,y:apply(source[s],hidden,x)});
  // Induction from demonstrations: local score counts exact matches; select shortest maximizer.
  const ranked=paths.map(p=>({p,score:examples.reduce((a,e)=>a+(apply(source[e.s],p,e.x)===e.y),0)})).sort((a,b)=>b.score-a.score||a.p.length-b.p.length||a.p.join("").localeCompare(b.p.join("")));
  const chosen=ranked[0].p;const one=ranked.find(r=>r.p.length===1).p;
  let row={task:t,hidden,learned:chosen,source_score:ranked[0].score,source_n:examples.length,targets:{}};
  for(const variant of ["new_graphs","shifted_structure","ambiguous"]){
   let m=out[variant],all=true,details=[];m.tasks++;
   for(const n of [24,36,48]){
    const g=make(n,variant==="new_graphs"?"base":variant,true),p=align(sig,g),actual=[0,1,2].map(i=>g.order.indexOf(i)),wrong=[p[1],p[2],p[0]];
    m.alignment_graphs++;m.correct_alignments+=p.every((v,i)=>v===actual[i]);let counts={n,aligned:0,unmapped:0,shuffled:0,one:0};
    for(const x of range(n)){const target=apply(g,hidden,x,actual);counts.aligned+=apply(g,chosen,x,p)===target;counts.unmapped+=apply(g,chosen,x)===target;counts.shuffled+=apply(g,chosen,x,wrong)===target;counts.one+=apply(g,one,x,p)===target;}
    all&&=counts.aligned===n;m.queries+=n;m.aligned_correct+=counts.aligned;m.unmapped_correct+=counts.unmapped;m.shuffled_alignment_correct+=counts.shuffled;m.one_step_correct+=counts.one;details.push({...counts,alignment:p,actual});
   }
   m.aligned_exact_tasks+=all;row.targets[variant]=details;
  }
  cases.push(row)
 }
 return{seed:17021,source_sizes:[12,14,18],source_demos_per_task:24,candidate_programs:paths.length,programs_tested:tasks.length,source_exact:cases.filter(c=>c.source_score===c.source_n).length,results:out,cases};
};
console.log(JSON.stringify(experiment(),null,2));
