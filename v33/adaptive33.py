"""Physical forward prediction and reversible plan revision on observed transitions.
Separate forward/backward gates; retirement after a contradicting observed transition
is a host-triggered engineering operation, not autonomous hypothesis induction.
"""
import argparse, json, random, time
from pathlib import Path
import numpy as np
from plan33 import Planner,oracle

class Adaptive(Planner):
 def __init__(self,*a,**kw):
  super().__init__(*a,**kw);self.fwd={};self.retired=[]
 def observe(self,s,a,t):
  key=s,a
  if self.forward.get(key)==t:return
  if key in self.forward:
   for l in (*self.links.pop(key,()),self.fwd.pop(key)):
    self.g.lib.f27_link_enable(l,0);self.retired.append(l)
   self.forward.pop(key);self.back[s*self.na+a]=self.g.link([self.actions[s,a]],[self.states[s]],self.delay)
  super().observe(s,a,t)
  l=self.g.link([self.actions[s,a]],[self.states[t]],self.delay)
  self.g.teach([self.actions[s,a],self.states[t]],[l]);self.g.consolidate(l,self.gain,0.,1);self.fwd[key]=l;self.g.lib.f27_link_enable(l,0)
 def predict(self,s,a,cut=False):
  self.g.reset();self.g.lib.f27_enable(1)
  for ls in self.links.values():
   for l in ls:self.g.lib.f27_link_enable(l,0)
  for l in self.fwd.values():self.g.lib.f27_link_enable(l,int(not cut))
  r=self.g.advance([self.actions[s,a]],30)+self.g.advance(steps=80)
  sp=r[self.g.e[self.states]].sum(1).astype(int);out=[int(i) for i,v in enumerate(sp) if v>=4]
  for l in self.fwd.values():self.g.lib.f27_link_enable(l,0)
  for ls in self.links.values():
   for l in ls:self.g.lib.f27_link_enable(l,1)
  return out,sp.tolist()

def run(seed,output):
 tic=time.monotonic();n=11;na=3;p=Adaptive(n,na,seed);old=p.g.b.local();br=p.g.b.bridge();rng=random.Random(seed);edges={};a=[];b=[]
 # Main chain 10 steps; reverse distractor. No transition for action 3.
 for s in range(n):
  aa=list(range(na));rng.shuffle(aa);a.append(aa[0]);b.append(aa[1])
  if s<n-1:edges[s,a[-1]]=s+1
  if s>0:edges[s,b[-1]]=s-1
 items=list(edges.items());rng.shuffle(items)
 for (s,j),v in items:p.observe(s,j,v)
 rows=[]
 def query(name,s,goal,cut=False):
  ch,lat,sp=p.plan(s,[goal],cut=cut,maxsteps=360);gold=oracle(edges,s,[goal]);rows.append(dict(type='plan',name=name,start=s,goal=goal,expected=gold,predicted=ch,correct=bool(ch and set(ch)<=set(gold)) if gold else not ch,latency_steps=lat,spikes=sp))
 def prediction(name,s,j,cut=False):
  ch,sp=p.predict(s,j,cut=cut);gold=[] if cut or (s,j) not in edges else [edges[s,j]];rows.append(dict(type='prediction',name=name,start=s,action=j,expected=gold,predicted=ch,correct=ch==gold,spikes=sp))
 for s in range(10):query('chain',s,10)
 for s in range(1,11):query('reverse',s,0)
 for s in [0,3,7]:query('cut',s,10,True)
 for (s,j) in list(edges):prediction('known',s,j)
 for s in range(n):prediction('unknown',s,next(j for j in range(na) if (s,j) not in edges))
 for s,j in list(edges)[:4]:prediction('cut_prediction',s,j,True)
 # Learn a shortcut by one new observed transition, then revise it after a
 # contradictory observation; test no old labels or path teacher.
 j=next(j for j in range(na) if (3,j) not in edges)
 edges[3,j]=10;p.observe(3,j,10);query('new_shortcut',3,10);prediction('new_shortcut',3,j)
 pp,ww=p.g.export();prev={tuple(z):float(w) for z,w in zip(pp,ww)}
 edges[3,j]=2;p.observe(3,j,2);query('revised_shortcut',3,10);prediction('revised_shortcut',3,j)
 pp,ww=p.g.export();now={tuple(z):float(w) for z,w in zip(pp,ww)}
 # Check unrelated learned contact weights (retired synapses remain stored).
 exact=all(now.get(k)==v for k,v in prev.items())
 for s,j in list(edges)[:8]:prediction('retained',s,j)
 r=dict(scope=__doc__,seed=seed,cells=p.g.n,contacts=len(ww),prior_contacts_unchanged=exact,retired_links=p.retired,rows=rows,physical=p.g.b.summary(),parent_exact=bool(np.array_equal(old,p.g.b.local()) and np.array_equal(br,p.g.b.bridge())),elapsed_s=time.monotonic()-tic)
 output.write_text(json.dumps(r,indent=2)+'\n');np.savez_compressed(output.with_suffix('.npz'),contacts=pp,weights=ww,seed=seed,cells=p.g.n);print(seed,{name:(sum(x['correct'] for x in rows if x['name']==name),sum(x['name']==name for x in rows)) for name in dict.fromkeys(x['name'] for x in rows)},'exact',exact,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.seed,a.output)
