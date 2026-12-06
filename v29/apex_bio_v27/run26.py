"""Fixed-parameter held-out evaluation of V26. All controls share data and topology.
No choice of intermediate concept, word or sequence is made by the host at recall.
"""
import argparse,hashlib,json,time
from pathlib import Path
from hierarchy26 import *

def init_fast(l):
 l.lib.lex_fast_compete.argtypes=[ct.c_float,ct.c_float,ct.c_int];l.lib.lex_fast_compete.restype=ct.c_int

def config(l,params,fast=(1.,.8,4)):
 l.consolidate(params);init_fast(l);assert l.lib.lex_fast_compete(*fast)==0

def audio_test(l,speed_pitch):
 rows=[]
 for j,w in enumerate(WORDS):
  for sp,pi in speed_pitch:
   s,f,i=l.probe(a=acoustic(w,sp,pi),rest=100);q=f[:18];z=np.where(q<0,100000,q);p=int(z.argmin()) if z.min()<100000 and (z==z.min()).sum()==1 else -1;strict=bool(p==j and (s[:18]>0).sum()==1)
   rows.append({'target':w,'speed':sp,'pitch':pi,'pred':WORDS[p] if p>=0 else None,'correct':p==j,'strict':strict,'spikes':s.tolist(),'first':f.tolist()})
 return {'n':len(rows),'correct':sum(x['correct'] for x in rows),'strict':sum(x['strict'] for x in rows),'rows':rows}

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('world26.json'));p.add_argument('--output',type=Path,required=True);p.add_argument('--save',type=Path,required=True);p.add_argument('--seed',type=int,default=73);p.add_argument('--cells',type=int,default=4000);p.add_argument('--threads',type=int,default=1);p.add_argument('--audio-per',type=int,default=5);p.add_argument('--train-limit',type=int);p.add_argument('--test-limit',type=int);p.add_argument('--audio-gain',type=float,default=1.5);p.add_argument('--audio-cal',action='store_true');p.add_argument('--fast',type=float,nargs=3,default=[1,.8,4]);p.add_argument('--parent',type=Path);a=p.parse_args();start=time.monotonic();d=json.loads(a.data.read_text());l=Hier(a.cells,a.seed,a.threads);parents=None
 if a.parent:
  z=np.load(a.parent,allow_pickle=False);assert int(z['cells'])==a.cells and int(z['seed'])==a.seed;l.lib.load_bridge(z['weights']);l.lib.local_weights(z['local'],1);parents=(l.b.bridge(),l.b.local());assert np.array_equal(z['weights'],parents[0]) and np.array_equal(z['local'],parents[1])
 params=(1.5,1.,.5,1.,a.audio_gain,.8,0.,1);fast=(a.fast[0],a.fast[1],int(a.fast[2]));rows=d['test'][:a.test_limit];train=d['train'][:a.train_limit]
 out={'scope':'Deep physical core with engineered shape descriptors, learned noun->word bindings, physical E/I competition and measured order. Fixed lexical and role allocation; not autonomous grammar or open-domain speech. Training resets between diagnostic episodes, inference continuous within sentence. Teacher lexical groups directly stimulated in training.','seed':a.seed,'cells':a.cells,'data_sha256':hashlib.sha256(a.data.read_bytes()).hexdigest(),'train_n':len(train),'test_n':len(rows),'vocab':WORDS,'params':params,'fast':fast,'conditions':{},'audio_cal':[]}
 def write():
  out.update(elapsed_s=time.monotonic()-start,physical=l.b.summary(),parent_exact=bool(parents is None or (np.array_equal(parents[0],l.b.bridge()) and np.array_equal(parents[1],l.b.local()))));a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 out['training']=l.teach(train,a.audio_per);print('training finished',len(train),len(out['training']['audio']),flush=True);write()
 if a.audio_cal:
  for gain in [.8,1.2,1.5,2.,3.]:
   q=list(params);q[4]=gain;config(l,q,fast);r=audio_test(l,[(154,59)]);rr={'gain':gain,'correct':r['correct'],'strict':r['strict'],'n':r['n']};print('audio cal',rr,flush=True);out['audio_cal'].append(rr);write()
  best=max(out['audio_cal'],key=lambda x:(x['strict'],x['correct']));params=list(params);params[4]=best['gain'];out['params']=params
 config(l,params,fast);w,delay=l.state();out.update(contacts=len(w),nonzero=int((w>0).sum()));np.savez_compressed(a.save,w=w,d=delay,seed=a.seed,cells=a.cells,params=params,fast=fast,vocab=WORDS)
 for name,kw in [('learned',{}),('lateral_off',{'inh':False}),('all_off',{'enabled':False})]:
  r=assess(l,rows,rest=100,**kw);out['conditions'][name]=r;print(name,{k:v for k,v in r.items() if k!='rows'},flush=True);write()
 if a.cells<500000:
  # Same physical weights but no learned order delay. Rebuild all fast projections.
  q=list(params);q[-1]=0;config(l,q,fast);r=assess(l,rows,rest=100);out['conditions']['order_off']=r;print('order_off',{k:v for k,v in r.items() if k!='rows'},flush=True);write();config(l,params,fast)
 out['audio']=audio_test(l,[(181,66),(108,33)]);print('audio',out['audio']['correct'],out['audio']['strict'],out['audio']['n'],flush=True);write();assert out['physical']['invalid_compartment_steps']==0 and out['parent_exact']
if __name__=='__main__':main()
