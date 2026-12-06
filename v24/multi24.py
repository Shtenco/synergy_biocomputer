"""Physical composition with ten independent learned permutations, no host routing.
Small calibration on seed 42; report fresh seeds separately. Diagnostic windows reset.
"""
import argparse,ctypes as ct,hashlib,json,time
from pathlib import Path
import numpy as np
from bench import Brain,F
I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
class Circuit:
 def __init__(self,cells,seed,roles,classes,width,edges,kinds=None,parent=None,legacy=None,threads=4):
  self.b=Brain(cells,seed,threads);self.lib=self.b.lib;self.roles=roles;self.classes=classes;self.width=width;self.edges=edges;self.parent=parent;self.legacy=legacy
  for name,args,ret in [('multi_init',[ct.c_int]*4+[I,I,I,ct.c_int],ct.c_int),('multi_enable',[ct.c_int],None),('multi_link',[ct.c_int,ct.c_int],None),('multi_indices',[I],None),('multi_weights',[F,ct.c_int],None),('multi_observe',[ct.c_int],None),('multi_consolidate',[ct.c_float],ct.c_int),('multi_reset_fast',[],None),('reset_probe',[],None),('chain_init',[],ct.c_int),('chain_indices',[I],None),('chain_weights',[F,ct.c_int],None),('chain_configure',[ct.c_int],None),('chain_reset_fast',[],None)]:
   f=getattr(self.lib,name);f.argtypes=args;f.restype=ret
  if parent:
   with np.load(parent,allow_pickle=False) as z:
    assert int(z['cells'])==cells and int(z['seed'])==seed
    self.lib.load_bridge(z['weights']);self.lib.local_weights(z['local'],1)
    assert np.array_equal(z['weights'],self.b.bridge()) and np.array_equal(z['local'],self.b.local())
  self.parent_br=self.b.bridge();self.parent_lc=self.b.local();self.old_chain=None
  if legacy:
   assert self.lib.chain_init()==0
   with np.load(legacy,allow_pickle=False) as z:
    assert int(z['cells'])==cells and int(z['seed'])==seed
    self.old_chain=np.ascontiguousarray(z['chain'],np.float32);self.lib.chain_weights(self.old_chain,1);self.old_ids=np.empty(288,np.int32);self.lib.chain_indices(self.old_ids);self.old_ids=self.old_ids.reshape(3,3,32);assert np.array_equal(self.old_ids,z['indices'])
  kinds=np.zeros(roles,np.int32) if kinds is None else np.asarray(kinds,np.int32)
  assert self.lib.multi_init(roles,classes,width,len(edges),np.array([i for i,j in edges],np.int32),np.array([j for i,j in edges],np.int32),kinds,9)==0
  self.ids=np.empty(roles*classes*width,np.int32);self.lib.multi_indices(self.ids);self.ids=self.ids.reshape(roles,classes,width);self.lib.configure(1,1);self.lib.multi_enable(1);self.lib.chain_configure(0)
 def reset(self):self.lib.reset_probe();self.lib.multi_reset_fast();self.lib.chain_reset_fast()
 def pulse(self,pairs,partial=None,seed=0,amp=30):
  x=np.zeros(self.b.h,np.float32);rng=np.random.default_rng(seed)
  for r,k in pairs:
   ids=self.ids[r,k];ids=ids if partial is None else rng.choice(ids,partial,replace=False);x[ids]=amp
  return x
 def counts(self,r):return r[self.ids].sum(2).astype(int).tolist()
 def setlinks(self,disable=()):
  for l in range(len(self.edges)):self.lib.multi_link(l,int(l not in disable))
 def weights(self):
  w=np.empty(len(self.edges)*(self.classes*self.width)**2,np.float32);self.lib.multi_weights(w,0);return w
 def parent_exact(self):
  yes=np.array_equal(self.b.bridge(),self.parent_br) and np.array_equal(self.b.local(),self.parent_lc)
  if self.old_chain is not None:
   x=np.empty_like(self.old_chain);self.lib.chain_weights(x,0);yes=yes and np.array_equal(x,self.old_chain)
  return bool(yes)
 def old_probe(self,steps=25,rest=45):
  self.lib.multi_enable(0);self.lib.chain_configure(3);out=[]
  for k in range(3):
   self.reset();x=np.zeros(self.b.h,np.float32);x[self.old_ids[0,k,:24]]=30;y=self.b.advance(x,steps=steps)+self.b.advance(steps=rest);out.append(y[self.old_ids].sum(2).astype(int).tolist())
  self.lib.chain_configure(0);self.lib.multi_enable(1);return out

def winner(counts):return int(np.argmax(counts)) if max(counts)>0 and counts.count(max(counts))==1 else -1

def main():
 p=argparse.ArgumentParser();p.add_argument('--cells',type=int,default=12000);p.add_argument('--seed',type=int,default=42);p.add_argument('--map-seed',type=int,default=2401);p.add_argument('--hops',type=int,default=10);p.add_argument('--classes',type=int,default=4);p.add_argument('--width',type=int,default=32);p.add_argument('--cue',type=int,default=24);p.add_argument('--teach',type=int,default=30);p.add_argument('--cue-steps',type=int,default=25);p.add_argument('--recall',type=int,default=130);p.add_argument('--gain',type=float,default=5);p.add_argument('--reps',type=int,default=1);p.add_argument('--parent',type=Path);p.add_argument('--legacy',type=Path);p.add_argument('--controls',choices=['none','one','all'],default='all');p.add_argument('--threads',type=int,default=4);p.add_argument('--output',type=Path,required=True);p.add_argument('--save',type=Path);a=p.parse_args();start=time.monotonic()
 c=Circuit(a.cells,a.seed,a.hops+1,a.classes,a.width,[(i,i+1) for i in range(a.hops)],parent=a.parent,legacy=a.legacy,threads=a.threads);rng=np.random.default_rng(a.map_seed);m=np.stack([rng.permutation(a.classes) for _ in range(a.hops)]);res={'config':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'scope':'Engineered groups, separately learned links; parity batching of nonadjacent teacher pairs. No intermediate host cue. Each query tests multiple depths in same continuous trial. Diagnostic reset between independent queries.','mappings':m.tolist(),'training':[],'rows':[]}
 def write():
  res.update(physical=c.b.summary(),elapsed_s=time.monotonic()-start,parent_exact=c.parent_exact());a.output.write_text(json.dumps(res,indent=2)+'\n')
 c.setlinks(range(a.hops))
 for parity in range(2):
  links=range(parity,a.hops,2)
  for k in range(a.classes):
   c.reset();pairs=[p for l in links for p in [(l,k),(l+1,int(m[l,k]))]];y=c.b.advance(c.pulse(pairs),steps=a.teach)
   for l in links:c.lib.multi_observe(l)
   res['training'].append({'parity':parity,'cue':k,'spikes':c.counts(y)});print('teach',parity,k,flush=True);write()
 assert c.lib.multi_consolidate(a.gain)==0
 w=c.weights();res['nonzero']=int(np.count_nonzero(w));res['contacts']=len(w);res['max_weight']=float(w.max());print('learned',res['nonzero'],len(w),flush=True);write()
 if a.save:np.savez_compressed(a.save,weights=w,indices=c.ids,mappings=m,cells=a.cells,seed=a.seed)
 cond=[('learned',[],range(a.classes),a.reps)]
 if a.controls=='all':cond += [(f'cut_{l}',[l],range(a.classes),1) for l in sorted(set([0,a.hops//2,a.hops-1]))]+[('untrained',list(range(a.hops)),range(a.classes),1)]
 if a.controls=='one':cond += [(f'cut_{l}',[l],[0],1) for l in sorted(set([0,a.hops//2,a.hops-1]))]
 for name,off,queries,reps in cond:
  c.setlinks(off)
  for rep in range(reps):
   for k in queries:
    c.reset();y=c.b.advance(c.pulse([(0,k)],partial=a.cue,seed=242000+rep*100+k),steps=a.cue_steps)+c.b.advance(steps=a.recall);counts=c.counts(y);pred=[winner(x) for x in counts];gold=[k]
    for l in range(a.hops):gold.append(int(m[l,gold[-1]]))
    row={'condition':name,'cue':k,'rep':rep,'expected':gold,'pred':pred,'spikes':counts,'correct':pred[-1]==gold[-1],'depth_correct':[x==y for x,y in zip(pred,gold)]};res['rows'].append(row);print(name,k,pred,gold,flush=True);write()
 if a.legacy:res['legacy_probe']=c.old_probe();write()
 assert res['parent_exact'] and res['physical']['invalid_compartment_steps']==0
 print('FINAL',[(n,sum(r['correct'] for r in res['rows'] if r['condition']==n),sum(r['condition']==n for r in res['rows'])) for n,*_ in cond],flush=True)
if __name__=='__main__':main()
