"""Local interactive transfer probe, NOT ARC-AGI-3.
Learn an observed transition graph and plan to the nearest unexplored action.
Physical encoder is frozen V31 (2k cells); search/memory are host algorithms.
No coordinates, goal, map or reward model are passed to the policy.
"""
import collections, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'apex_bio_v31_followup'))
from arc_adapter31 import Encoder

class World:
 def __init__(self,seed,family):
  r=random.Random(seed);self.n=5;self.pos=(0,0);self.family=family;self.moves=[(1,0),(-1,0),(0,1),(0,-1)];r.shuffle(self.moves)
  # A path along top and right is always open. Stage 1 target also on it.
  self.goal=(4,4);self.key=(0,r.randrange(1,5));self.has_key=family!=2
  free=[(y,x) for y in range(1,5) for x in range(4)]
  self.walls=set(r.sample(free,5)) if family else set()
 def obs(self):
  a=np.zeros((64,64),np.uint8)
  def paint(p,c):
   y,x=p;a[2+12*y:2+12*(y+1),2+12*x:2+12*(x+1)]=c
  for p in self.walls:paint(p,8)
  paint(self.goal,5 if self.has_key else 6)
  if not self.has_key:paint(self.key,4)
  paint(self.pos,2);return a
 def step(self,i):
  dy,dx=self.moves[i];y,x=self.pos;q=(y+dy,x+dx)
  if 0<=q[0]<self.n and 0<=q[1]<self.n and q not in self.walls:self.pos=q
  if self.pos==self.key:self.has_key=True
  return self.obs(),self.has_key and self.pos==self.goal

class Policy:
 def __init__(self,seed,mode):
  self.rng=random.Random(seed);self.mode=mode;self.edges={};self.visits=collections.Counter();self.conflicts=0
 def act(self,s):
  acts=list(range(4));self.rng.shuffle(acts)
  if self.mode=='random':return acts[0]
  if self.mode=='visits':return min(acts,key=lambda a:self.visits[s,a])
  # BFS only over previously observed transitions. Return first move on
  # shortest path to an untried state/action; no goal coordinate provided.
  todo=collections.deque([(s,None)]);seen={s}
  while todo:
   u,first=todo.popleft()
   for a in acts:
    if (u,a) not in self.edges:return a if first is None else first
   for a in acts:
    v=self.edges[u,a]
    if v not in seen:seen.add(v);todo.append((v,a if first is None else first))
  return min(acts,key=lambda a:self.visits[s,a])
 def observe(self,s,a,t):
  if (s,a) in self.edges and self.edges[s,a]!=t:self.conflicts+=1
  self.edges[s,a]=t;self.visits[s,a]+=1

def run():
 enc=Encoder();cache={};rows=[];start=time.monotonic();budget=80
 def raw(x):return hashlib.sha256(x.tobytes()).hexdigest()
 def physical(x):
  k=raw(x)
  if k not in cache:cache[k]=enc.encode(x)
  return cache[k]
 for family in range(3):
  for seed in range(3200+family*100,3208+family*100):
   for mode,representation in [('random','raw'),('visits','raw'),('graph','raw'),('visits','physical'),('graph','physical')]:
    env=World(seed,family);p=Policy(seed+123,mode);f=raw if representation=='raw' else physical;s=f(env.obs());won=False
    for step in range(budget):
     a=p.act(s);x,won=env.step(a);t=f(x);p.observe(s,a,t);s=t
     if won:break
    rows.append(dict(family=family,seed=seed,mode=mode,representation=representation,won=bool(won),actions=step+1,transitions=len(p.edges),conflicts=p.conflicts))
   print(family,seed,flush=True)
 stats={}
 for r in rows:
  k=r['mode']+'_'+r['representation'];stats.setdefault(k,[]).append(r)
 summary={k:dict(wins=sum(x['won'] for x in v),n=len(v),mean_actions=sum(x['actions'] for x in v)/len(v),conflicts=sum(x['conflicts'] for x in v)) for k,v in stats.items()}
 result=dict(scope=__doc__,budget=budget,official_score=None,official_episodes=0,summary=summary,physical_cache_entries=len(cache),physical_unique_keys=len(set(cache.values())),physical=enc.b.summary(),elapsed_s=time.monotonic()-start,rows=rows)
 (ROOT/'explore32_results.json').write_text(json.dumps(result,indent=2)+'\n');print(summary,flush=True)
if __name__=='__main__':run()
