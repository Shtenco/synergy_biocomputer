"""V25 unsupervised sparse structural learning with physical recall.
The object-centered sensor preprocessing and evaluation-only classifier are explicit.
"""
import argparse,ctypes as ct,gzip,json,time
from pathlib import Path
import numpy as np
from bench import Brain,F
from dataset20 import render,SHAPES
I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
U=np.ctypeslib.ndpointer(dtype=np.uint64,flags='C_CONTIGUOUS')
class Concept:
 def __init__(self,n,seed,threads,fan=48,targets=64,gain=.45,sources=512,existing=None):
  self.b=existing if existing is not None else Brain(n,seed,threads);self.lib=self.b.lib;self.n=n;self.fan=fan;self.targets=targets
  for name,args,ret in [('concept_init',[ct.c_int]*4,ct.c_int),('concept_enable',[ct.c_int],None),('concept_indices',[I,I],None),('concept_reset_fast',[],None),('concept_learn',[ct.c_float,ct.c_int],ct.c_int),('concept_set_gain',[ct.c_float],None),('concept_stats',[U],None),('concept_export',[I,F,I],None),('concept_import',[I,F,I],ct.c_int),('reset_probe',[],None)]:
   f=getattr(self.lib,name);f.argtypes=args;f.restype=ret
  assert self.lib.concept_init(sources,targets,fan,seed+25)==0;self.src=np.empty(sources,np.int32);self.dst=np.empty(targets,np.int32);self.lib.concept_indices(self.src,self.dst);self.lib.concept_set_gain(gain);self.lib.configure(0,1);self.lib.concept_enable(1)
 def state(self):
  p=np.empty(self.targets*self.fan,np.int32);w=np.empty(len(p),np.float32);u=np.empty(self.targets,np.int32);self.lib.concept_export(p,w,u);return p,w,u
 def restore(self,s):assert self.lib.concept_import(*s)==0
 def stats(self):
  a=np.zeros(3,np.uint64);self.lib.concept_stats(a);return dict(zip(['learned_episodes','rewires','allocated_units'],map(int,a)))
 def trial(self,feat,learn=False,disable=False,novelty=.84,steps=30,rest=35,wide=False):
  self.lib.reset_probe();self.lib.concept_reset_fast();self.lib.concept_enable(not disable);v=np.zeros(self.b.h,np.float32)
  if wide:v[:]=np.tile(feat,(len(v)+len(feat)-1)//len(feat))[:len(v)]*30
  v[self.src]=np.resize(feat,len(self.src))*30;a=self.b.advance(v,steps=steps);source=a[self.src].copy();allocation=None
  if learn:allocation=int(self.lib.concept_learn(novelty,min(12,self.fan)))
  if rest:a+=self.b.advance(steps=rest)
  return source,a[self.dst].copy(),self.b.soma()[self.dst].copy(),allocation

def read_split(root,split,n,seed):
 rng=np.random.default_rng(seed);rows=[[] for _ in SHAPES];quota=n//len(SHAPES);counts=[0]*len(SHAPES)
 with gzip.open(root/f'world20_{split}.jsonl.gz','rt') as f:
  for l in f:
   r=json.loads(l);k=r['shapes'][1];counts[k]+=1
   if len(rows[k])<quota:rows[k].append(r)
   else:
    j=int(rng.integers(counts[k]))
    if j<quota:rows[k][j]=r
 a=[r for group in rows for r in group];rng.shuffle(a);return a

def stimulus(r):
 q=dict(r);q['first_xy']=[-4,-4];rng=np.random.default_rng(r['seed']);q['object_xy']=rng.uniform(-.06,.06,2).tolist();q['size']=[.01,float(rng.uniform(.62,.78))]
 im=render(q,n=16);on=(im.max(2)>.48).astype(np.float32).ravel();return np.concatenate([on,1-on]).astype(np.float32)

def classify(cal,labels,test,truth):
 cal=np.asarray(cal,float);test=np.asarray(test,float);m=cal.mean(0);sd=np.maximum(cal.std(0),.01);cal=(cal-m)/sd;test=(test-m)/sd
 cent=np.stack([cal[labels==k].mean(0) for k in range(len(SHAPES))]);pred=((test[:,None,:]-cent[None,:,:])**2).sum(2).argmin(1)
 return {'correct':int((pred==truth).sum()),'n':len(truth),'by_class':[int(((pred==truth)&(truth==k)).sum()) for k in range(len(SHAPES))],'pred':pred.tolist()}

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--data-seed',type=int,default=25001);p.add_argument('--cells',type=int,default=2000);p.add_argument('--seed',type=int,default=42);p.add_argument('--threads',type=int,default=1);p.add_argument('--train',type=int,default=200);p.add_argument('--dev',type=int,default=60);p.add_argument('--test',type=int,default=100);p.add_argument('--fan',type=int,default=48);p.add_argument('--targets',type=int,default=64);p.add_argument('--gain',type=float,default=.45);p.add_argument('--novelty',type=float,default=.84);p.add_argument('--output',type=Path,required=True);p.add_argument('--save',type=Path);a=p.parse_args();start=time.monotonic();c=Concept(a.cells,a.seed,a.threads,a.fan,a.targets,a.gain);initial=c.state();origbr=c.b.bridge();origlocal=c.b.local();rows={k:read_split(a.data,k,n,a.data_seed+len(k)) for k,n in [('train',a.train),('dev',a.dev),('test',a.test)]};features={k:[stimulus(r) for r in v] for k,v in rows.items()};ys={k:np.array([r['shapes'][1] for r in v]) for k,v in rows.items()};out={'config':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'scope':'Object-centered sensor crop, online structural competition uses measured physical spike counts, no labels passed. Independent episodes reset. Centroid labels fitted only on dev. Frozen/learned/disabled share all evaluation rows.','ids':{k:[r['id'] for r in v] for k,v in rows.items()},'classes':SHAPES,'runs':{}}
 def write():
  out.update(elapsed_s=time.monotonic()-start,physical=c.b.summary(),structural=c.stats(),parent_exact=bool(np.array_equal(origbr,c.b.bridge()) and np.array_equal(origlocal,c.b.local())));a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 def evaluate(name,disabled=False):
  feats={}
  for split in ['dev','test']:
   rr=[c.trial(f,disable=disabled) for f in features[split]];feats[split]={'source':np.stack([r[0] for r in rr]),'spikes':np.stack([r[1] for r in rr]),'voltage':np.stack([r[2] for r in rr])};feats[split]['joint']=np.concatenate([feats[split]['spikes'],feats[split]['voltage']],axis=1)
  out['runs'][name]={k:classify(feats['dev'][k],ys['dev'],feats['test'][k],ys['test']) for k in ['source','spikes','voltage','joint']};out['runs'][name]['active_targets_test']=int((feats['test']['spikes'].sum(0)>0).sum());out['runs'][name]['test_total_target_spikes']=int(feats['test']['spikes'].sum());print(name,{k:v['correct'] for k,v in out['runs'][name].items() if isinstance(v,dict)},'active',out['runs'][name]['active_targets_test'],flush=True);write()
 evaluate('frozen');allocations=[]
 for i,f in enumerate(features['train']):
  s,_,_,al=c.trial(f,learn=True,disable=True,novelty=a.novelty,rest=0);allocations.append(al)
  if (i+1)%50==0:print('train',i+1,c.stats(),flush=True)
 out['allocation_counts']=np.bincount(np.array(allocations)+2,minlength=a.targets+2).tolist();learned=c.state();out['changed_contacts']=int((learned[0]!=initial[0]).sum());out['raw_centroid']=classify(features['dev'],ys['dev'],features['test'],ys['test']);evaluate('learned');evaluate('disabled',True)
 if a.save:np.savez_compressed(a.save,pre=learned[0],weights=learned[1],uses=learned[2],source_ids=c.src,target_ids=c.dst,cells=a.cells,seed=a.seed,fan=a.fan,targets=a.targets)
 write();assert out['parent_exact'] and out['physical']['invalid_compartment_steps']==0
if __name__=='__main__':main()
