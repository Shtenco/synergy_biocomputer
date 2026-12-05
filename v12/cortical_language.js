// V12: reduced event-driven cortical cell network, not the full HH solver.
const experiment=function experiment(raw){
 const parse=s=>s.split("\n").filter(x=>x.startsWith("# text = ")).slice(0,-1).map(x=>x.slice(9).toLowerCase().normalize("NFC"));
 const dedup=a=>[...new Set(a)];const test=dedup(parse(raw.test)),tset=new Set(test),dev=dedup(parse(raw.dev)).filter(x=>!tset.has(x)),blocked=new Set([...dev,...test]);
 const data={train:dedup([...parse(raw.train),...parse(raw.extra)]).filter(x=>!blocked.has(x)),dev,test};
 const alphabet=[...new Set([...data.train.join(""),"↵","�"])],ids=new Map(alphabet.map((x,i)=>[x,i])),V=alphabet.length,end=ids.get("↵"),unk=ids.get("�");
 const encode=s=>Int32Array.from([...s].map(x=>ids.get(x)??unk).concat(end));
 const sets=Object.fromEntries(Object.entries(data).map(([k,v])=>[k,v.map(encode)]));
 const hist=new Float64Array(V).fill(1);for(const seq of sets.train)for(const x of seq)hist[x]++;const all=hist.reduce((a,b)=>a+b,0);for(let i=0;i<V;i++)hist[i]/=all;
 const K=6,L=2;
 class Cortex{
  constructor(width){this.width=width;this.N=V*width*L;this.pre=new Int32Array(this.N*K).fill(-1);this.g=new Uint8Array(this.N*K);this.uses=new Uint32Array(this.N);this.out=new Uint32Array(this.N*V);this.sum=new Uint32Array(this.N);this.events=0;this.rewires=0;this.updates=0;this.reset()}
  reset(){this.prev1=this.prev2=this.p1=this.p2=this.old1=this.old2=-1}
  activate(x,learn,erase=false){
   const w=this.width,off=V*2+1;
   const f=[this.prev1<0?-1:this.prev1,this.prev2<0?-1:V+this.prev2,this.p1<0?-1:off+this.p1,this.p2<0?-1:off+this.p2,this.old1<0?-1:off+this.N+this.old1,this.old2<0?-1:off+this.N+this.old2];
   if(erase)f.fill(-1);const chosen=[-1,-1];
   for(let layer=0;layer<2;layer++){
    const start=(layer*V+x)*w;let best=-Infinity,win=start,matchWin=0,free=-1;
    for(let j=0;j<w;j++){const i=start+j;if(this.uses[i]===0&&free<0)free=i;let v=0,m=0,base=i*K;for(let k=0;k<K;k++)if(f[k]>=0&&this.pre[base+k]===f[k]){v+=this.g[base+k]*(k<2?(layer===0?2:1):(layer===0?1:2));m++}
     const score=v-.12*Math.log1p(this.uses[i]);if(score>best){best=score;win=i;matchWin=m}}
    if(learn&&matchWin<2&&free>=0)win=free;
    if(learn){this.uses[win]++;const base=win*K;for(let k=0;k<K;k++){if(f[k]<0)continue;if(this.pre[base+k]===f[k])this.g[base+k]=Math.min(15,this.g[base+k]+1);else if(this.g[base+k]>0)this.g[base+k]--;else{this.pre[base+k]=f[k];this.g[base+k]=3;this.rewires++}}this.events++}
    chosen[layer]=win;
   }
   this.prev2=this.prev1;this.prev1=x;this.old1=this.p1;this.old2=this.p2;this.p1=chosen[0];this.p2=chosen[1];return chosen
  }
  learn(a,y){for(const i of a){this.out[i*V+y]++;this.sum[i]++;this.updates++}}
  predict(a){const p=new Float64Array(V);for(let j=0;j<V;j++)p[j]=.05*hist[j];for(const i of a){const z=this.sum[i]+5;for(let j=0;j<V;j++)p[j]+=.475*(this.out[i*V+j]+5*hist[j])/z}return p}
  train(seqs){for(const seq of seqs){this.reset();for(let t=0;t<seq.length-1;t++)this.learn(this.activate(seq[t],true),seq[t+1])}}
  evaluate(seqs,erase=false){let n=0,c=0,loss=0;for(const seq of seqs){this.reset();for(let t=0;t<seq.length-1;t++){const p=this.predict(this.activate(seq[t],false,erase)),y=seq[t+1];let m=0;for(let j=1;j<V;j++)if(p[j]>p[m])m=j;c+=m===y;loss-=Math.log2(p[y]);n++}}return{n,correct:c,bpc:loss/n,perplexity:2**(loss/n)}}
  sample(prefix,seed){this.reset();let a=null;for(const x of [...prefix])a=this.activate(ids.get(x)??unk,false);let out=prefix;for(let t=0;t<120;t++){const p=this.predict(a);seed=(Math.imul(seed,1664525)+1013904223)>>>0;let q=seed/4294967296,j=0;while(j<V-1&&(q-=p[j])>0)j++;if(j===end)break;out+=alphabet[j];a=this.activate(j,false)}return out}
 }
 const neural=[];for(const w of [5,50]){const start=Date.now(),c=new Cortex(w);c.train(sets.train);neural.push({width:w,neurons:c.N,learnable_slots:c.N*(K+V),dendritic_slots:c.N*K,prediction_synapses:c.N*V,active_cells:c.uses.reduce((a,x)=>a+(x>0),0),changed_dendritic_slots:c.g.reduce((a,x)=>a+(x>0),0),observed_output_synapses:c.out.reduce((a,x)=>a+(x>0),0),events:c.events,rewires:c.rewires,updates:c.updates,validation:c.evaluate(sets.dev),test:c.evaluate(sets.test),memory_erased:c.evaluate(sets.test,true),examples:["наука ","человек ","новая модель "].map((p,i)=>c.sample(p,42+i)),seconds:(Date.now()-start)/1000})}
 const banks=Array.from({length:7},()=>new Map());
 for(const seq of sets.train)for(let t=1;t<seq.length;t++){let key="";for(let k=1;k<=Math.min(6,t);k++){key=seq[t-k]+","+key;let b=banks[k].get(key);if(!b)banks[k].set(key,b={n:0,c:new Map()});b.n++;b.c.set(seq[t],(b.c.get(seq[t])||0)+1)}}
 function ev(seqs,max){let n=0,c=0,loss=0;for(const seq of seqs)for(let t=1;t<seq.length;t++){let p=Float64Array.from(hist),key="";for(let k=1;k<=Math.min(max,t);k++){key=seq[t-k]+","+key;const b=banks[k].get(key);if(!b)continue;const z=b.n+4;for(let j=0;j<V;j++)p[j]*=4/z;for(const [j,v] of b.c)p[j]+=v/z}const y=seq[t];let m=0;for(let j=1;j<V;j++)if(p[j]>p[m])m=j;c+=m===y;loss-=Math.log2(p[y]);n++}return{n,correct:c,bpc:loss/n,perplexity:2**(loss/n)}}
 const validation=Array.from({length:7},(_,order)=>({order,...ev(sets.dev,order)}));const best=validation.reduce((a,b)=>a.bpc<=b.bpc?a:b).order;
 return{counts:Object.fromEntries(Object.entries(data).map(([k,v])=>[k,{sentences:v.length,characters:v.reduce((a,x)=>a+[...x].length,0),targets:sets[k].reduce((a,x)=>a+x.length-1,0)}])),vocab:V,neural,ngram:{validation,selected_order:best,test:ev(sets.test,best)},data_ratio_to_v11:data.train.join("").length/63267};
};
const fs=require("fs"),raw={};["train","extra","dev","test"].forEach((p,i)=>raw[p]=fs.readFileSync(process.argv[i+2],"utf8").split("\n").slice(0,p==="train"?96000:p==="extra"?60000:6000).join("\n"));console.log(JSON.stringify(experiment(raw),null,2));
