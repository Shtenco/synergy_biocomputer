"""Reverse neural planning on observed directed transitions, V31 eight-compartment solver.
No graph search at recall. The oracle is evaluation only. State/action ensembles
and observation IDs are engineered; teaching replays observed transitions, never optimal paths.
"""
import argparse, collections, json, random, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'apex_bio_v31_followup'/'engine'))
sys.path.insert(1,str(ROOT.parent/'apex_bio_v31'/'apex_bio_v27'))
from graph27 import Graph

class Planner:
 def __init__(self,n,na,seed,gain=3.,delay=3,spacing=5):
  self.n=n;self.na=na;self.gain=gain;self.delay=delay
  self.states=np.arange(n)*spacing;self.actions=np.arange(n,n+n*na).reshape(n,na)*spacing
  self.g=Graph((n+n*na)*spacing,max(2000,((20*(n+n*na)*spacing+199)//200)*200),seed,1)
  self.g.lib.f27_enable(0);self.links={};self.forward={};self.back=[]
  for s in range(n):
   for a in range(na):self.back.append(self.g.link([self.actions[s,a]],[self.states[s]],delay))
 def observe(self,s,a,t):
  if (s,a) in self.forward:
   if self.forward[s,a]!=t:raise ValueError('nonstationary transition; revision not implemented')
   return
  self.forward[s,a]=t
  if t==s:return
  l=self.g.link([self.states[t]],[self.actions[s,a]],self.delay);b=self.back[s*self.na+a]
  self.g.teach([self.states[t],self.actions[s,a],self.states[s]],[l,b]);self.g.consolidate(l,self.gain,0.,1);self.g.consolidate(b,self.gain,0.,1)
  self.links[s,a]=(l,b)
 def plan(self,s,goals,cut=False,maxsteps=220,threshold=4):
  self.g.reset();self.g.lib.f27_enable(1)
  if cut:
   for l,b in self.links.values():self.g.lib.f27_link_enable(l,0)
  cue=[int(self.states[u]) for u in goals];seen=np.zeros(self.na,np.int32);first=[None]*self.na;step=0
  # Only goal is stimulated. Read first motor threshold crossing; no BFS.
  while step<maxsteps:
   r=self.g.advance(cue if step<30 else (),steps=5);step+=5
   seen+=r[self.g.e[self.actions[s]]].sum(1).astype(int)
   for a,z in enumerate(seen):
    if z>=threshold and first[a] is None:first[a]=step
   if any(x is not None for x in first):break
  earliest=min((x for x in first if x is not None),default=None)
  chosen=[a for a,x in enumerate(first) if x==earliest] if earliest is not None else []
  if cut:
   for l,b in self.links.values():self.g.lib.f27_link_enable(l,1)
  return chosen,first,seen.tolist()

def oracle(edges,s,goals):
 d={g:0 for g in goals};q=collections.deque(goals)
 while q:
  t=q.popleft()
  for (u,a),v in edges.items():
   if v==t and u not in d:d[u]=d[t]+1;q.append(u)
 if s not in d or d[s]==0:return []
 return [a for (u,a),v in edges.items() if u==s and d.get(v,999)==d[s]-1]

def make_edges(seed,n=7,na=3):
 rng=random.Random(seed);q=list(range(n));rng.shuffle(q);edges={}
 for u in range(n):
  aa=list(range(na));rng.shuffle(aa);v=q[(q.index(u)+1)%n];edges[u,aa[0]]=v
  edges[u,aa[1]]=rng.choice([i for i in range(n) if i not in (u,v)])
 return edges

def run(seed,gain,output,quick=False):
 t=time.monotonic();n=7;na=3;edges=make_edges(seed,n,na);p=Planner(n,na,seed,gain);old=p.g.b.local();br=p.g.b.bridge()
 items=list(edges.items());random.Random(seed+1).shuffle(items)
 for (s,a),v in items:p.observe(s,a,v)
 pairs=[(s,v) for s in range(n) for v in range(n) if s!=v];random.Random(seed+2).shuffle(pairs)
 if quick:pairs=pairs[:12]
 rows=[]
 for cut in [False,True]:
  for s,v in pairs:
   gold=oracle(edges,s,[v]);chosen,lat,sp=p.plan(s,[v],cut=cut)
   rows.append(dict(start=s,goal=v,optimal=gold,predicted=chosen,latency_steps=lat,spikes=sp,cut=cut,correct=bool(chosen and set(chosen)<=set(gold)),abstain=not chosen))
  print(seed,cut,sum(r['correct'] for r in rows if r['cut']==cut),len(pairs),'abstain',sum(r['abstain'] for r in rows if r['cut']==cut),flush=True)
 pp,w=p.g.export();np.savez_compressed(output.with_suffix('.npz'),contacts=pp,weights=w,seed=seed,cells=p.g.n)
 result=dict(scope=__doc__,seed=seed,gain=gain,cells=p.g.n,contacts=len(w),edges=[[s,a,v] for (s,a),v in edges.items()],rows=rows,parent_exact=bool(np.array_equal(old,p.g.b.local()) and np.array_equal(br,p.g.b.bridge())),physical=p.g.b.summary(),elapsed_s=time.monotonic()-t)
 output.write_text(json.dumps(result,indent=2)+'\n');return result
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,default=3300);a.add_argument('--gain',type=float,default=3);a.add_argument('--quick',action='store_true');a.add_argument('--output',type=Path,required=True);q=a.parse_args();run(q.seed,q.gain,q.output,q.quick)
