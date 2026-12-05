// V10 morphology: learned local suffix rewrite associations; not a biological neuron model.
// Download UD Russian-GSD r2.17 files and run: node morphology.js train.conllu dev.conllu test.conllu
const experiment=function experiment(raw){
 const POS=new Set(["NOUN","ADJ","VERB","AUX","PROPN","PRON","DET"]);
 const lower=s=>s.toLowerCase().normalize("NFC");
 function parse(s){let sentences=[],row=[];for(const line of s.split("\n")){if(line.startsWith("# sent_id")||!line.trim()){if(row.length)sentences.push(row);row=[]}else if(/^\d+\t/.test(line)){const a=line.split("\t");if(a.length>=10)row.push({form:lower(a[1]),lemma:lower(a[2]),pos:a[3],f:a[5]});}}
 // A range can end mid-sentence; drop the unclosed last row.
 return sentences;}
 const sets=Object.fromEntries(Object.entries(raw).map(([k,v])=>[k,parse(v)]));
 const tr=sets.train.flat();const seen=new Set(tr.map(x=>x.lemma));
 function eligible(x){return POS.has(x.pos)&&/^[а-яё]+$/u.test(x.lemma)&&/^[а-яё]+$/u.test(x.form)&&x.f!=="_"}
 function rule(x){let i=0;while(i<x.lemma.length&&i<x.form.length&&x.lemma[i]===x.form[i])i++;return JSON.stringify([x.lemma.slice(i),x.form.slice(i)])}
 function apply(lemma,r){const [a,b]=JSON.parse(r);return lemma.endsWith(a)?lemma.slice(0,lemma.length-a.length)+b:null}
 function feat(x){const f=Object.fromEntries(x.f.split("|").map(s=>s.split("=")));const key=ks=>ks.map(k=>`${k}=${f[k]||"_"}`).join("|");return [x.pos+"|"+x.f,x.pos+"|"+key(["Case","Number","Gender","Animacy","Variant","Degree","Tense","Person","Mood","VerbForm","Voice"]),x.pos+"|"+key(["Case","Number","Gender","Variant","Tense","Person","VerbForm"]),x.pos+"|"+key(["Case","Number","Tense","Person","VerbForm"]),x.pos]}
 const maps=new Map(),exact=new Map();
 function add(m,k,v){let c=m.get(k);if(!c)m.set(k,c=new Map());c.set(v,(c.get(v)||0)+1)}
 for(const x of tr.filter(eligible)){const r=rule(x),ff=feat(x);add(exact,x.lemma+"|"+ff[0],x.form);
  for(let t=0;t<ff.length;t++)for(let n=0;n<=Math.min(5,x.lemma.length);n++)add(maps,t+"|"+ff[t]+"|"+(n?x.lemma.slice(-n):""),r);
 }
 const rank=m=>[...m.entries()].sort((a,b)=>b[1]-a[1]||a[0].localeCompare(b[0],"ru"))[0]?.[0];
 function predict(x,mode,alpha=2){
  if(mode==="identity")return x.lemma;
  const ff=feat(x);
  const ex=exact.get(x.lemma+"|"+ff[0]);
  if(mode==="lookup")return ex?rank(ex):x.lemma;
  if(mode==="hybrid"&&ex)return rank(ex);
  const scores=new Map();
  // Most specific compatible local banks receive more weight. Each bank normalized independently.
  for(let t=0;t<ff.length;t++)for(let n=0;n<=(mode==="tags"?0:Math.min(5,x.lemma.length));n++){
   const c=maps.get(t+"|"+ff[t]+"|"+(n?x.lemma.slice(-n):""));if(!c)continue;
   const z=[...c.values()].reduce((a,b)=>a+b,0),w=(1/(1+t*1.5))*(1+n)**alpha*z/(z+4);
   for(const [r,count] of c){const y=apply(x.lemma,r);if(y!==null)scores.set(y,(scores.get(y)||0)+w*count/z)}
  }
  return rank(scores)||x.lemma;
 }
 const dev=sets.dev.flat().filter(eligible),test=sets.test.flat().filter(eligible);
 const unseen=x=>!seen.has(x.lemma);
 const modes=["identity","lookup","tags","suffix","hybrid"];
 const hyper=[0,1,2,3,4].map(a=>({a,acc:dev.filter(unseen).filter(x=>predict(x,"suffix",a)===x.form).length}));
 const alpha=hyper.sort((a,b)=>b.acc-a.acc||a.a-b.a)[0].a;
 function evaluate(xs,mode){const by={},groups={all:xs,unseen:xs.filter(unseen),seen:xs.filter(x=>!unseen(x)),changed:xs.filter(x=>x.lemma!==x.form),unseen_changed:xs.filter(x=>unseen(x)&&x.lemma!==x.form)};
 for(const [k,rows] of Object.entries(groups))by[k]={n:rows.length,correct:rows.filter(x=>predict(x,mode,alpha)===x.form).length};
 for(const pos of POS){const rows=xs.filter(x=>x.pos===pos&&unseen(x));by["unseen_"+pos]={n:rows.length,correct:rows.filter(x=>predict(x,mode,alpha)===x.form).length}}
 return by;}
 const metrics=Object.fromEntries(modes.map(m=>[m,evaluate(test,m)]));
 const failures=test.filter(x=>unseen(x)&&predict(x,"suffix",alpha)!==x.form).slice(0,15).map(x=>({lemma:x.lemma,pos:x.pos,features:x.f,pred:predict(x,"suffix",alpha),expected:x.form}));
 // Controlled realization from user-authored semantic frames, not source sentences.
 const frames=[
  [["новый","ADJ","Case=Nom|Degree=Pos|Gender=Fem|Number=Sing"],["модель","NOUN","Animacy=Inan|Case=Nom|Gender=Fem|Number=Sing"],["помогать","VERB","Aspect=Imp|Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin|Voice=Act"],["исследователь","NOUN","Animacy=Anim|Case=Dat|Gender=Masc|Number=Plur"],["решать","VERB","Aspect=Imp|VerbForm=Inf|Voice=Act"],["сложный","ADJ","Case=Acc|Degree=Pos|Number=Plur"],["задача","NOUN","Animacy=Inan|Case=Acc|Gender=Fem|Number=Plur"]],
  [["молодой","ADJ","Case=Nom|Degree=Pos|Gender=Fem|Number=Sing"],["учительница","NOUN","Animacy=Anim|Case=Nom|Gender=Fem|Number=Sing"],["прочитать","VERB","Aspect=Perf|Gender=Fem|Mood=Ind|Number=Sing|Tense=Past|VerbForm=Fin|Voice=Act"],["интересный","ADJ","Case=Acc|Degree=Pos|Gender=Fem|Number=Sing"],["книга","NOUN","Animacy=Inan|Case=Acc|Gender=Fem|Number=Sing"]],
  [["маленький","ADJ","Case=Nom|Degree=Pos|Number=Plur"],["робот","NOUN","Animacy=Inan|Case=Nom|Gender=Masc|Number=Plur"],["построить","VERB","Aspect=Perf|Mood=Ind|Number=Plur|Tense=Past|VerbForm=Fin|Voice=Act"],["прочный","ADJ","Case=Acc|Degree=Pos|Gender=Masc|Number=Sing|Animacy=Inan"],["мост","NOUN","Animacy=Inan|Case=Acc|Gender=Masc|Number=Sing"]]
 ];
 const examples=frames.map(frame=>({lemmas:frame.map(x=>x[0]),output:frame.map(([lemma,pos,f])=>predict({lemma,pos,f:f.split("|").sort().join("|")},"hybrid",alpha)).join(" ")+".",unseen:frame.filter(x=>!seen.has(x[0])).map(x=>x[0])}));
 return {counts:Object.fromEntries(Object.entries(sets).map(([k,v])=>[k,{sentences:v.length,tokens:v.flat().length,eligible:v.flat().filter(eligible).length}])),train_lemmas:seen.size,local_banks:maps.size,local_links:[...maps.values()].reduce((s,c)=>s+c.size,0),selected_alpha:alpha,dev_hyper:hyper,metrics,failures,examples};
};
const fs=require("fs");const paths=process.argv.slice(2);if(paths.length!==3)throw Error("Need train dev test paths");const raw={};["train","dev","test"].forEach((part,i)=>{const n=part==="train"?24000:6000;raw[part]=fs.readFileSync(paths[i],"utf8").split("\n").slice(0,n).join("\n")});console.log(JSON.stringify(experiment(raw),null,2));
