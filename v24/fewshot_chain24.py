"""Compose ten withheld relations: each link excludes its queried pair from training.
Bijection is a supplied hypothesis, not an inferred algebraic law.
All intermediate states are propagated physically; mappings used only to generate/evaluate tasks.
"""
import argparse,ctypes as ct,json,time
from pathlib import Path
import numpy as np
from multi24 import Circuit,winner

def main():
 p=argparse.ArgumentParser();p.add_argument('--classes',type=int,default=4);p.add_argument('--cells',type=int,default=12000);p.add_argument('--seed',type=int,default=93);p.add_argument('--map-seed',type=int,default=2481);p.add_argument('--threads',type=int,default=1);p.add_argument('--output',type=Path,required=True);a=p.parse_args();start=time.monotonic();H=10;C=a.classes;W=32;K=C*W
 c=Circuit(a.cells,a.seed,H+1,C,W,[(l,l+1) for l in range(H)],threads=a.threads);rng=np.random.default_rng(a.map_seed);m=np.stack([rng.permutation(C) for _ in range(H)]);query=int(rng.integers(C));held=[query]
 for l in range(H):held.append(int(m[l,held[-1]]))
 supports=[[k for k in range(C) if k!=held[l]] for l in range(H)];rows=[]
 for n in ('multi_bijective_init','multi_bijective_update'):
  f=getattr(c.lib,n);f.argtypes=[ct.c_int,ct.c_float];f.restype=ct.c_int
 c.setlinks(range(H))
 for l in range(H):assert c.lib.multi_bijective_init(l,1)==0
 for parity in range(2):
  links=range(parity,H,2)
  for j in range(C-1):
   c.reset();pairs=[p for l in links for p in [(l,supports[l][j]),(l+1,int(m[l,supports[l][j]]))]];c.b.advance(c.pulse(pairs),steps=30)
   for l in links:assert c.lib.multi_bijective_update(l,1)==0
 w=c.weights();print('learned',a.classes,a.seed,'nonzero',np.count_nonzero(w),flush=True)
 for name in ['with_prior','remove_prior']:
  ww=w.reshape(H,K,K).copy()
  if name=='remove_prior':
   for l in range(H):ww[l,:,held[l]*W:(held[l]+1)*W]=0
  c.lib.multi_weights(np.ascontiguousarray(ww.ravel()),1);c.setlinks()
  for k in range(C):
   c.reset();y=c.b.advance(c.pulse([(0,k)],partial=24,seed=249000+k),steps=25)+c.b.advance(steps=130);s=c.counts(y);pred=[winner(x) for x in s];gold=[k]
   for l in range(H):gold.append(int(m[l,gold[-1]]))
   row={'condition':name,'cue':k,'heldout_all_links':k==query,'expected':gold,'pred':pred,'spikes':s,'correct':pred==gold};rows.append(row);print(name,k,pred,gold,flush=True)
  d={'scope':'10 chained bijections, each target query edge absent from all teaching. Induced by synaptic exclusion prior. Only initial cue at recall. Removing uncommitted prior on all links is an ablation, not a matched trained competitor.','classes':C,'cells':a.cells,'seed':a.seed,'map_seed':a.map_seed,'contacts':len(w),'nonzero':int(np.count_nonzero(w)),'support_pairs':H*(C-1),'heldout_query':query,'heldout_path':held,'mappings':m.tolist(),'supports':supports,'rows':rows,'physical':c.b.summary(),'elapsed_s':time.monotonic()-start,'parent_exact':c.parent_exact()};a.output.write_text(json.dumps(d,indent=2)+'\n')
 assert d['parent_exact'] and d['physical']['invalid_compartment_steps']==0
if __name__=='__main__':main()
