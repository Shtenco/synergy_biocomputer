"""Generic experiment interface; outputs transcribed from actual spikes only."""
import ctypes as ct
import numpy as np
from bench import Brain,F
I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
class Graph:
 def __init__(self,groups,cells=None,seed=27,threads=1,offset=0,existing=None):
  self.n=cells or max(2000,((groups*20+offset+199)//200)*200);self.b=existing if existing is not None else Brain(self.n,seed,threads);self.lib=self.b.lib;self.groups=groups
  for name,args,ret in [('f27_init',[ct.c_int]*2,ct.c_int),('f27_link',[ct.c_int,I,ct.c_int,I,ct.c_int],ct.c_int),('f27_enable',[ct.c_int],None),('f27_link_enable',[ct.c_int]*2,None),('f27_indices',[I,I],None),('f27_observe',[ct.c_int],ct.c_int),('f27_consolidate',[ct.c_int,ct.c_float,ct.c_float,ct.c_int],ct.c_int),('f27_reset',[],None),('f27_contacts',[],ct.c_int),('f27_export',[I,F],None),('lex_kinetics',[ct.c_int]+[ct.c_float]*5,ct.c_int),('reset_probe',[],None)]:
   f=getattr(self.lib,name);f.argtypes=args;f.restype=ret
  assert self.lib.f27_init(groups,offset)==0;self.e=np.empty(groups*16,np.int32);self.i=np.empty(groups*4,np.int32);self.lib.f27_indices(self.e,self.i);self.e=self.e.reshape(groups,16);self.i=self.i.reshape(groups,4);self.lib.configure(0,1);assert self.lib.lex_kinetics(1,30,15,.05,0,1.3)==0
 def link(self,src,dst,delay=1):
  s=np.array(src,np.int32);d=np.array(dst,np.int32);n=self.lib.f27_link(len(s),s,len(d),d,delay);assert n>=0;return n
 def reset(self):self.lib.reset_probe();self.lib.f27_reset()
 def current(self,groups,amp=30):
  x=np.zeros(self.n,np.float32)
  for g in groups:x[self.e[g]]=amp;x[self.i[g]]=amp
  return x
 def advance(self,groups=(),steps=30):
  x=self.current(groups);return self.b.advance(x[:self.n//2],x[self.n//2:],steps=steps)
 def teach(self,groups,links,reset=True):
  if reset:self.reset()
  self.lib.f27_enable(0);r=self.advance(groups,30)
  for l in links:assert self.lib.f27_observe(l)==0
  return r
 def consolidate(self,l,gain,inh,mode):assert self.lib.f27_consolidate(l,gain,inh,mode)==0
 def probe(self,groups,rest=110,reset=True,disabled=()):
  if reset:self.reset()
  self.lib.f27_enable(1)
  for l in disabled:self.lib.f27_link_enable(l,0)
  r=self.advance(groups,30)+self.advance(steps=rest)
  for l in disabled:self.lib.f27_link_enable(l,1)
  return r[self.e].sum(1).astype(int)
 def export(self):
  n=self.lib.f27_contacts();p=np.empty(n*5,np.int32);w=np.empty(n,np.float32);self.lib.f27_export(p,w);return p.reshape(n,5),w

def unique(counts,groups):
 r=[g for g in groups if counts[g]>0];return r[0] if len(r)==1 else -1
