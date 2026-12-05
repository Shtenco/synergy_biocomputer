// V11 autonomous character generation baseline; not a biophysical network.
const experiment=function experiment(raw){
 const parse=s=>s.split("\n").filter(x=>x.startsWith("# text = ")).slice(0,-1).map(x=>x.slice(9).toLowerCase().normalize("NFC"));
 const data=Object.fromEntries(Object.entries(raw).map(([k,v])=>[k,parse(v)]));
 const alphabet=[...new Set(data.train.join("").split("")),"↵","�"];const ids=new Map(alphabet.map((x,i)=>[x,i]));const unk=ids.get("�"),end=ids.get("↵"),V=alphabet.length;
 const encode=s=>[...s].map(c=>ids.get(c)??unk).concat(end);
 const train=data.train.map(encode),dev=data.dev.map(encode),test=data.test.map(encode);
 const orders=6,banks=Array.from({length:orders+1},()=>new Map());
 for(const seq of train){let hist=[];for(const y of seq){for(let k=0;k<=Math.min(orders,hist.length);k++){const key=hist.slice(hist.length-k).join(",");let b=banks[k].get(key);if(!b)banks[k].set(key,b={n:0,c:new Map()});b.n++;b.c.set(y,(b.c.get(y)||0)+1)}hist.push(y)}}
 function predict(h,order){let p=new Float64Array(V).fill(1/V);for(let k=0;k<=Math.min(order,h.length);k++){const b=banks[k].get(h.slice(h.length-k).join(","));if(!b)continue;const z=b.n+4;for(let i=0;i<V;i++)p[i]*=4/z;for(const [i,c] of b.c)p[i]+=c/z;}return p}
 function evaluate(seqs,order){let loss=0,n=0,correct=0;for(const seq of seqs){let h=[];for(const y of seq){const p=predict(h,order);loss-=Math.log(p[y]);correct+=p.indexOf(Math.max(...p))===y;n++;h.push(y)}}return {n,correct,bits_per_character:loss/n/Math.LN2,perplexity:Math.exp(loss/n)}}
 const validation=[0,1,2,3,4,5,6].map(k=>({order:k,...evaluate(dev,k)}));const best=validation.reduce((a,b)=>a.bits_per_character<b.bits_per_character?a:b).order;
 const metrics=[0,1,2,3,4,5,6].map(k=>({order:k,...evaluate(test,k)}));
 let state=42;function rand(){state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296}
 const samples=["наука ","человек ","новая модель "].map(prefix=>{let h=[...prefix].map(c=>ids.get(c)??unk),out=prefix;for(let i=0;i<100;i++){const p=predict(h,best);let u=rand(),j=0;while(j<V-1&&(u-=p[j])>0)j++;if(j===end)break;out+=alphabet[j];h.push(j)}return out});
 return{counts:Object.fromEntries(Object.entries(data).map(([k,v])=>[k,{sentences:v.length,characters:v.join("").length}])),vocabulary:V,best_order:best,validation,metrics,samples};
};
const fs=require("fs");let raw={};["train","dev","test"].forEach((p,i)=>raw[p]=fs.readFileSync(process.argv[i+2],"utf8").split("\n").slice(0,p==="train"?12000:3000).join("\n"));console.log(JSON.stringify(experiment(raw),null,2));
