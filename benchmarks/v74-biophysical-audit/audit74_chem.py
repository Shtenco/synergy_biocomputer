"""Paired intervention in optional extracellular glutamate/GABA cycle only.
All other chemistry and learned contacts stay enabled. Restore same checkpoint
per process; same V71 input, scoring and 90 ms observation. No training.
"""
import argparse,ctypes as ct,json
from pathlib import Path
import numpy as np
import expand69 as ex
import roles71
import unify61 as u
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=2);p.add_argument('--steps',type=int,default=900);p.add_argument('--cycle-off',action='store_true');a=p.parse_args();a.mode='normal';a.out.mkdir(parents=True,exist_ok=False);x,m=ex.load(a.cp);g=x[0].g;l=g.lib
 if a.cycle_off:assert l.configure_chem37(0)==0
 l.pools_audit37.argtypes=[np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')];l.pools_audit37.restype=ct.c_int
 orig=g.advance;reset=g.reset;step=0;measure=[];cur=[]
 def new_reset():
  global step,cur
  reset();step=0;cur=[]
 def advance(groups=(),steps=30):
  global step
  r=orig(groups,steps);step+=steps
  if step in (30,60,300,600,a.steps):
   q=np.zeros(20,np.float64);rc=l.pools_audit37(q);cur.append(dict(step=step,physical=g.b.summary(),pools=q.reshape(2,10).tolist() if rc==0 else None))
  if step==a.steps:
   measure.append(cur);u.tr.dump(a.out/'chemistry.json',dict(cycle_enabled=not a.cycle_off,measure=measure))
  return r
 g.reset=new_reset;g.advance=advance
 roles71.trial(a,x,m)
