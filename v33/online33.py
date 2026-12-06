"""Online local interactive benchmark, not ARC-AGI-3.
Observed frames are interned as state IDs. Only the learned physical reverse graph
chooses nonlocal routes; frontier detection and local exploration are host logic.
A matched BFS oracle is run as a separate policy, never consulted for neural actions.
"""
import argparse, collections, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
from plan33 import Planner
ROOT=Path(__file__).resolve().parent
class World:
 def __init__(self,seed,family):
  r=random.Random(seed);self.n=3;self.pos=(0,0);self.family=family;self.moves=[(1,0),(-1,0),(0,1),(0,-1)];r.shuffle(self.moves)
  self.goal=(2,2);self.key=(0,r.randrange(1,3));self.has_key=family!=2
  self.walls=set(r.sample([(1,0),(1,1),(2,0),(2,1)],1)) if family else set()
 def obs(self):
  a=np.zeros((64,64),np.uint8)
  def paint(p,c):
   y,x=p;a[2+20*y:2+20*(y+1),2+20*x:2+20*(x+1)]=c
  for p in self.walls:paint(p,8)
  paint(self.goal,5 if self.has_key else 6)
  if not self.has_key:paint(self.key,4)
  paint(self.pos,2);return a
 def step(self,i):
  dy,dx=self.moves[i];y,x=self.pos;q=(y+dy,x+dx)
  if 0<=q[0]<self.n and 0<=q[1]<self.n and q not in self.walls:self.pos=q
  if self.pos==self.key:self.has_key=True
  return self.obs(),self.has_key and self.pos==self.goal
class Agent:
 def __init__(self,seed,mode,n):
  self.rng=random.Random(seed);self.mode=mode;self.ids={};self.visits=collections.Counter();self.edges={};self.queries=0;self.abstained=0;self.trials=[];self.plan=Planner(n,4,seed) if mode in ('physical','cut') else None
 def intern(self,a):
  h=hashlib.sha256(a.tobytes()).hexdigest()
  if h not in self.ids:self.ids[h]=len(self.ids)
  return self.ids[h]
 def action(self,s):
  acts=list(range(4));self.rng.shuffle(acts)
  if self.mode=='random':return acts[0]
  local=[a for a in acts if (s,a) not in self.edges]
  if local:return local[0]
  if self.mode=='bfs':
   q=collections.deque([(s,None)]);seen={s}
   while q:
    u,f=q.popleft()
    if any((u,a) not in self.edges for a in acts):return f
    for a in acts:
     v=self.edges[u,a]
     if v not in seen:seen.add(v);q.append((v,a if f is None else f))
  if self.plan is not None:
   goals=[u for u in range(len(self.ids)) if any((u,a) not in self.edges for a in acts)]
   if goals:
    self.queries+=1;choice,lat,sp=self.plan.plan(s,goals,cut=self.mode=='cut',maxsteps=260)
    # Selection of a tie is independent of environment and goal. If the
    # motor path is silent, the same least-visited fallback as baseline.
    self.trials.append(dict(state=s,frontier=goals,choices=choice,latency_steps=lat))
    if choice:return next(a for a in acts if a in choice)
    self.abstained+=1
  return min(acts,key=lambda a:self.visits[s,a])
 def learn(self,s,a,t):
  if self.plan:self.plan.observe(s,a,t)
  if (s,a) in self.edges and self.edges[s,a]!=t:raise RuntimeError('state alias')
  self.edges[s,a]=t;self.visits[s,a]+=1

def run(family,start,count,output,budget=60):
 rows=[];tic=time.monotonic()
 for seed in range(start,start+count):
  for mode in ['random','visits','bfs','physical','cut']:
   env=World(seed,family);p=Agent(seed+123,mode,18 if family==2 else 9);s=p.intern(env.obs());win=False
   for step in range(budget):
    a=p.action(s);frame,win=env.step(a);t=p.intern(frame);p.learn(s,a,t);s=t
    if win:break
   r=dict(seed=seed,family=family,mode=mode,won=bool(win),actions=step+1,transitions=len(p.edges),physical_queries=p.queries,physical_abstained=p.abstained,queries=p.trials)
   if p.plan:r.update(cells=p.plan.g.n,physical=p.plan.g.b.summary(),contacts=p.plan.g.lib.f27_contacts())
   rows.append(r);print({k:r[k] for k in ['seed','family','mode','won','actions','physical_queries','physical_abstained']},flush=True)
   output.write_text(json.dumps(dict(scope=__doc__,rows=rows,elapsed_s=time.monotonic()-tic,budget=budget,official_score=None,official_episodes=0),indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family',type=int,required=True);p.add_argument('--start',type=int,required=True);p.add_argument('--count',type=int,default=1);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.family,a.start,a.count,a.output)
