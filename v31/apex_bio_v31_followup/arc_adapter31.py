"""ARC-AGI-3 observation/action adapter prototype.
Uses V31 physical solver for a fresh 2k-cell sensory encoder, external visit
counts for exploration, no trained ARC policy and no hidden game information.
Local mock tests are NOT ARC-AGI-3. Official SDK path is opt-in and logs failure.
"""
import argparse,collections,ctypes as ct,hashlib,importlib.util,json,os,random,socket,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'engine'));from bench import Brain

def frame(obs):
 a=np.asarray(obs.frame if hasattr(obs,'frame') else obs)
 if a.ndim==3:a=a[-1]
 if a.shape!=(64,64) or not np.issubdtype(a.dtype,np.integer) or np.any((a<0)|(a>15)):raise ValueError('expected 64x64 integer palette frame')
 return a.astype(np.uint8)
class Encoder:
 def __init__(self):
  self.b=Brain(2000,3133,1);self.lib=self.b.lib;self.lib.configure(0,1);self.lib.reset_probe.argtypes=[];self.lib.reset_probe.restype=None
  rng=np.random.default_rng(3133);self.indices=rng.integers(0,16*16*4,1000)
 def encode(self,a):
  # Reduce 4x4 pixel patches to center samples and encode palette bits.
  x=((a[2::4,2::4,None]>>np.arange(4))&1).astype(np.float32).ravel();v=np.ascontiguousarray(30*x[self.indices]);self.lib.reset_probe();s=self.b.advance(v,steps=30);z=self.b.soma();return hashlib.sha256(np.r_[s.astype(np.uint8),np.clip(np.rint(z+150),0,255).astype(np.uint8)].tobytes()).hexdigest()
class Explorer:
 def __init__(self,seed,mode='physical',encoder=None):self.rng=random.Random(seed);self.mode=mode;self.e=encoder;self.visits=collections.Counter()
 def choose(self,obs,actions):
  a=frame(obs);key=self.e.encode(a) if self.mode=='physical' else hashlib.sha256(a.tobytes()).hexdigest();cand=[]
  for act in actions:
   name=act.name if hasattr(act,'name') else str(act)
   if hasattr(act,'is_complex') and act.is_complex():
    # Only visible frame and candidate coordinates; no game-specific heuristics.
    bg=int(np.bincount(a.ravel(),minlength=16).argmax());pixels=np.argwhere(a!=bg)
    pts=[tuple(map(int,pixels[self.rng.randrange(len(pixels))])) for _ in range(min(8,len(pixels)))] if len(pixels) else []
    pts += [(self.rng.randrange(64),self.rng.randrange(64)) for _ in range(2)]
    cand.extend((act,{'x':x,'y':y},(name,x,y)) for y,x in pts)
   else:cand.append((act,{},(name,)))
  if not cand:raise ValueError('no available actions')
  if self.mode=='random':choice=self.rng.choice(cand)
  else:
   m=min(self.visits[key,c[2]] for c in cand);choice=self.rng.choice([c for c in cand if self.visits[key,c[2]]==m]);self.visits[key,choice[2]]+=1
  return choice[0],choice[1]
class Mock:
 """Unknown action permutation on a 4x4 grid, goal hidden from agent except pixels."""
 def __init__(self,seed):
  r=random.Random(seed);self.pos=(0,0);self.goal=(r.randrange(1,4),r.randrange(1,4));self.moves=[(1,0),(-1,0),(0,1),(0,-1)];r.shuffle(self.moves)
 def obs(self):
  a=np.zeros((64,64),np.uint8);y,x=self.goal;a[y*16:(y+1)*16,x*16:(x+1)*16]=5;y,x=self.pos;a[y*16:(y+1)*16,x*16:(x+1)*16]=2;return a
 def step(self,i):
  dy,dx=self.moves[i];y,x=self.pos;self.pos=(max(0,min(3,y+dy)),max(0,min(3,x+dx)));return self.obs(),self.pos==self.goal

def local():
 rows=[];e=Encoder()
 for mode in ['physical','raw','random']:
  for seed in range(3100,3106):
   m=Mock(seed);a=m.obs();p=Explorer(seed+31,mode,e);won=False
   for step in range(40):
    act,data=p.choose(a,list(range(4)));a,won=m.step(act)
    if won:break
   rows.append({'mode':mode,'seed':seed,'won':won,'actions':step+1});print(rows[-1],flush=True)
 return {'scope':'local synthetic mock only, 6 games per policy, fresh 2k V31 solver encoder, no trained ARC weights','rows':rows,'summary':{m:{'wins':sum(x['won'] for x in rows if x['mode']==m),'n':6,'mean_actions':sum(x['actions'] for x in rows if x['mode']==m)/6} for m in ['physical','raw','random']},'physical':e.b.summary(),'official_score':None,'official_episodes':0}
def official(game,budget,offline_dir):
 # Use official SDK contract; no score fabricated on dependency/network failure.
 import arc_agi
 from arcengine import GameState
 kw={}
 if offline_dir:kw={'operation_mode':arc_agi.OperationMode.OFFLINE,'environments_dir':str(offline_dir)}
 arc=arc_agi.Arcade(**kw);env=arc.make(game,save_recording=True)
 if env is None:raise RuntimeError('SDK could not create environment')
 obs=env.reset();p=Explorer(3131,'physical',Encoder());rows=[]
 for i in range(budget):
  if obs is None:raise RuntimeError('missing observation')
  if obs.state in (GameState.WIN,GameState.GAME_OVER):break
  act,data=p.choose(obs,env.action_space);obs=env.step(act,data=data);rows.append({'action':str(act),'data':data,'state':str(obs.state) if obs else None})
 sc=arc.get_scorecard();return {'scope':'SDK public game integration, not official leaderboard submission','game':game,'rows':rows,'scorecard':str(sc),'official_score':None,'official_episodes':int(bool(rows))}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--game');p.add_argument('--budget',type=int,default=100);p.add_argument('--offline-dir',type=Path);p.add_argument('--output',type=Path,default=ROOT/'arc_mock31.json');a=p.parse_args()
 if a.game:
  try:r=official(a.game,a.budget,a.offline_dir)
  except Exception as e:r={'scope':'SDK execution failed, no official score','status':'not_run','error':repr(e),'official_score':None,'official_episodes':0}
 else:r=local()
 a.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n');print(r.get('summary',r),flush=True)
