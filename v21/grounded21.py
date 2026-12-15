"""V21 sparse covariance learning, actual eight-compartment neurons, isolated cue windows.
Vocabulary labels only in environment and evaluation. Old parent preserved."""
import argparse,ctypes as ct,json,time,hashlib,resource
from pathlib import Path
import numpy as np
from bench import Brain,F
import legacy_sensory as sensory
R=Path(__file__).resolve().parent
WORDS=sensory.WORDS+['треугольник','крест'];sensory.WORDS[:]=WORDS

def scene(k,seed):
 if k<6:return sensory.scene(k,seed)
 rng=np.random.default_rng(seed);y,x=np.mgrid[-1:1:24j,-1:1:24j];cx,cy=rng.uniform(-.075,.075,2);scale=rng.uniform(.86,1.12);u=(x-cx)/scale;v=(y-cy)/scale
 if k==6:p=(np.abs(u)<(.58-v)*.62)&(v>=-.51)&(v<=.58)
 else:p=((abs(u)<.17)&(abs(v)<.61))|((abs(v)<.17)&(abs(u)<.61))
 a=p.astype(float)+rng.normal(0,.025,p.shape);dy,dx=np.gradient(a);edge=np.sqrt(dx*dx+dy*dy);z=np.zeros_like(a)
 return np.concatenate([c.ravel() for c in [a,edge,abs(dx)-abs(dy),z,z,z]]).astype(np.float32)

def main():
 p=argparse.ArgumentParser();p.add_argument('--cells',type=int,default=2000);p.add_argument('--parent',type=Path);p.add_argument('--steps',type=int,default=60);p.add_argument('--reps',type=int,default=2);p.add_argument('--test-reps',type=int,default=1);p.add_argument('--gains',type=float,nargs='+',default=[16,32,64]);p.add_argument('--retains',type=float,nargs='+',default=[0,.5]);p.add_argument('--output',default='pilot21.json');p.add_argument('--control',action='store_true');p.add_argument('--seed',type=int,default=42);p.add_argument('--save',action='store_true');a=p.parse_args();start=time.monotonic();b=Brain(a.cells,a.seed,5);n=b.n;h=b.h
 b.lib.reset_probe.argtypes=[];b.lib.reset_probe.restype=None;b.lib.contrast_bridge.argtypes=[F,ct.c_int,ct.c_float,ct.c_float];b.lib.contrast_bridge.restype=None
 if a.parent:
  z=np.load(a.parent,allow_pickle=False);assert int(z['cells'])==n and int(z['seed'])==a.seed;b.lib.load_bridge(z['weights']);b.lib.local_weights(z['local'],1)
  assert np.array_equal(z['weights'],b.bridge()) and np.array_equal(z['local'],b.local())
 base=b.bridge();local=b.local();vr=sensory.Receptors(h,3456,a.seed+1);ar=sensory.Receptors(h,256,a.seed+2)
 def currents(k,s):return np.ascontiguousarray(vr(scene(k,s))*(30/105),np.float32)
 def audio(k,s):return np.ascontiguousarray(ar(sensory.acoustic(WORDS[k],s))*(30/105),np.float32)
 def trial(v=None,u=None,bridge=True):b.lib.reset_probe();b.lib.configure(int(bridge),1);return b.advance(v,u,steps=a.steps)
 result={'cells':n,'seed':a.seed,'steps':a.steps,'words':WORDS,'train_reps':a.reps,'test_reps':a.test_reps,'parent_sha256':hashlib.sha256(a.parent.read_bytes()).hexdigest() if a.parent else None,'teacher':[],'conditions':[],'notes':'Training uses real paired spike counts. Evaluation uses independent acoustic input-current masks; verifies separate physical teacher patterns below. Independent diagnostic windows reset fast state.'}
 def write():result['elapsed_s']=time.monotonic()-start;result['physical']=b.summary();(R/a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 train=[]
 for rep in range(a.reps):
  for k in range(8):
   v=currents(k,51000+100*rep+k);u=audio(k,52000+100*rep+k);r=trial(v,u,False);train.append(r);row={'class':k,'rep':rep,'visual_spikes':int(r[:h].sum()),'auditory_spikes':int(r[h:].sum())};result['teacher'].append(row);print('teacher',row,flush=True);write()
 X=np.ascontiguousarray(np.stack(train),np.float32);del train
 tests=[(k,currents(k,61000+rep*100+k)) for rep in range(a.test_reps) for k in range(8)]
 refs=[audio(k,62000+k)>0 for k in range(8)]
 Rf=np.stack(refs).astype(np.float32);Rf-=Rf.mean(1,keepdims=True);Rf/=np.maximum(np.linalg.norm(Rf,axis=1,keepdims=True),1e-8)
 val=[]
 for k in range(8):
  y=trial(u=audio(k,63000+k),bridge=False)[h:];s=Rf@(y-y.mean());pred=int(s.argmax()) if max(s)>1e-8 else -1;val.append({'k':k,'prediction':pred,'spikes':int(y.sum()),'scores':s.tolist()});print('audio validation',k,pred,flush=True);write()
 result['audio_reference_validation']=val;write()
 def evaluate(name):
  rows=[]
  for k,v in tests:
   y=trial(v)[h:];z=y-y.mean();norm=float(np.linalg.norm(z));scores=Rf@z/max(norm,1e-8);pred=int(scores.argmax()) if max(scores)>1e-8 else -1;row={'class':k,'prediction':pred,'correct':pred==k,'scores':scores.tolist(),'spikes':int(y.sum()),'active':int((y>0).sum())};rows.append(row);print(name,k,pred,row['spikes'],flush=True)
  w=b.bridge();s={'name':name,'correct':sum(x['correct'] for x in rows),'old_correct':sum(x['correct'] for x in rows if x['class']<6),'new_correct':sum(x['correct'] for x in rows if x['class']>=6),'n':len(rows),'changed':int((w!=base).sum()),'mean_abs_delta':float(np.mean(abs(w-base))),'rows':rows};result['conditions'].append(s);print('SUMMARY',name,s['correct'],s['old_correct'],s['new_correct'],flush=True);write();return s
 evaluate('parent')
 for g in a.gains:
  for retain in a.retains:
   b.lib.load_bridge(base);b.lib.contrast_bridge(X,len(X),g,retain);evaluate(f'gain{g}_retain{retain}');
   if a.save:np.savez_compressed(R/f'checkpoint_g{g}_r{retain}.npz',weights=b.bridge(),local=b.local(),cells=n,seed=a.seed)
 if a.control:
  b.lib.load_bridge(base);rng=np.random.default_rng(828);Y=X.copy();Y[:,h:]=X[rng.permutation(len(X)),h:];b.lib.contrast_bridge(Y,len(X),a.gains[0],a.retains[0]);evaluate('shuffled')
  b.lib.load_bridge(np.zeros_like(base));evaluate('erased')
 result['physical']=b.summary();result['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024;write();assert result['physical']['invalid_compartment_steps']==0
if __name__=='__main__':main()
