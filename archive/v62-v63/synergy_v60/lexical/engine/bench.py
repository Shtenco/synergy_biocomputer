"""V20 deep-biophysics pilot. Parent checkpoint exact bridge migration, no claimed language training."""
from pathlib import Path
import argparse,ctypes as ct,json,time,hashlib,resource,os
import numpy as np
ROOT=Path(__file__).resolve().parent
F=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS'); D=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
class Brain:
 def __init__(self,n,seed=42,threads=5):
  self.n=n;self.h=n//2;self.zero=np.zeros(self.h,np.float32);self.lib=ct.CDLL(os.getenv('BIO_ENGINE',str(ROOT/'deep.so')))
  for name,args in [('init',[ct.c_int]*3),('configure',[ct.c_int]*2),('load_bridge',[F]),('save_bridge',[F]),('learn_bridge',[F,ct.c_float]),('advance',[F,F,ct.c_int,ct.c_int,ct.c_float,F]),('summary',[D]),('local_weights',[F,ct.c_int]),('soma',[F])]:
   f=getattr(self.lib,name);f.argtypes=args;f.restype=ct.c_int if name=='init' else None
  if self.lib.init(n,seed,threads):raise ValueError('Invalid topology')
 def advance(self,v=None,a=None,steps=40,learn=False,reward=0):
  out=np.empty(self.n,np.float32);self.lib.advance(self.zero if v is None else v,self.zero if a is None else a,steps,int(learn),reward,out);return out
 def summary(self):
  a=np.empty(16,np.float64);self.lib.summary(a);return dict(zip(['cells','simulated_ms','min_mV','max_mV','min_ca_uM','max_ca_uM','min_atp_proxy','min_Ko_mM','max_Ko_mM','distinct_spiking_cells','invalid_compartment_steps','arrivals','released_fraction_sum','weight_update_events','last_window_spikes','mean_glia_proxy'],a.tolist()))
 def bridge(self):
  w=np.empty(self.h*64,np.float32);self.lib.save_bridge(w);return w
 def local(self):
  w=np.empty(self.n*16,np.float32);self.lib.local_weights(w,0);return w
 def soma(self):
  w=np.empty(self.n,np.float32);self.lib.soma(w);return w

def main():
 p=argparse.ArgumentParser();p.add_argument('--cells',type=int,default=2000);p.add_argument('--parent',type=Path);p.add_argument('--output',default='pilot.json');p.add_argument('--steps',type=int,default=100);p.add_argument('--threads',type=int,default=5);p.add_argument('--save',action='store_true');p.add_argument('--seed',type=int,default=42);p.add_argument('--chem-off',action='store_true');a=p.parse_args()
 start=time.monotonic();b=Brain(a.cells,a.seed,a.threads);b.lib.configure(1,not a.chem_off);res={'model':{'cells':b.n,'compartments':8*b.n,'ion_channel_families':11,'receptor_conductance_states_per_compartment':5,'chemical_fields_per_zone':22,'zones':b.n//100,'local_contacts':b.n*16,'bridge_contacts':b.h*64,'dt_ms':.1,'chemistry':not a.chem_off,'seed':a.seed},'stages':[]}
 if a.parent:
  with np.load(a.parent,allow_pickle=False) as z:
   assert int(z['cells'])==b.n and int(z['seed'])==a.seed
   orig=np.ascontiguousarray(z['weights']);b.lib.load_bridge(orig)
  res['migration']={'sha256':hashlib.sha256(a.parent.read_bytes()).hexdigest(),'bridge_values_exact':bool(np.array_equal(orig,b.bridge())),'weights_count':int(len(orig))};assert res['migration']['bridge_values_exact']
 else:orig=b.bridge()
 local=b.local();rng=np.random.default_rng(a.seed+888);v=np.where(rng.random(b.h)<.25,30.,0.).astype(np.float32);aud=np.where(rng.random(b.h)<.25,30.,0.).astype(np.float32)
 def phase(name,v=None,aud=None,learn=False,reward=0,steps=a.steps):
  t=time.monotonic();r=b.advance(v,aud,steps,learn,reward);q=b.summary();s=b.soma();q.update(name=name,steps=steps,wall_s=time.monotonic()-t,visual_spikes=int(r[:b.h].sum()),auditory_spikes=int(r[b.h:].sum()),visual_active=int((r[:b.h]>0).sum()),auditory_active=int((r[b.h:]>0).sum()),mean_soma_mV=float(s.mean()),median_soma_mV=float(np.median(s)));res['stages'].append(q);print(name,json.dumps(q),flush=True);(ROOT/a.output).write_text(json.dumps(res,indent=2)+'\n');assert q['invalid_compartment_steps']==0;return r
 phase('rest');phase('visual',v);r=phase('paired',v,aud,True,.5);b.lib.learn_bridge(r,.04);phase('post_learning_visual',v,learn=True,reward=.2);phase('silence');w=b.bridge();lw=b.local();res['learning']={'changed_bridge_weights':int((w!=orig).sum()),'changed_local_weights':int((lw!=local).sum()),'bridge_mean_abs_delta':float(np.mean(abs(w-orig))),'local_mean_abs_delta':float(np.mean(abs(lw-local)))};res['wall_s']=time.monotonic()-start;res['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024;print('FINAL',json.dumps(res['learning']),res['wall_s'],res['peak_rss_mib'],flush=True)
 if a.save:np.savez_compressed(ROOT/f'weights_{b.n}.npz',weights=w,local=lw,cells=b.n,seed=a.seed)
 (ROOT/a.output).write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
