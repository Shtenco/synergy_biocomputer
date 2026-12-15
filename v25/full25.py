"""Scale smoke test of V25 rewiring; preserve every V21/V23/V24 weight.
Only four training scenes: not large-scale language/recognition training.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from multi24 import Circuit,winner
from concept25 import Concept,read_split,stimulus,F

def main():
 p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--save',type=Path,required=True);a=p.parse_args();d=a.parent;start=time.monotonic()
 c=Circuit(500000,42,11,4,32,[(i,i+1) for i in range(10)],parent=d/'parent_v21.npz',legacy=d/'parent_chain23.npz',threads=4)
 z=np.load(d/'weights24_500k.npz',allow_pickle=False);prev=np.ascontiguousarray(z['weights']);assert np.array_equal(c.ids,z['indices']);c.lib.multi_weights(prev,1);assert np.array_equal(c.weights(),prev);c.lib.multi_enable(0);c.lib.chain_configure(0)
 k=Concept(500000,42,4,fan=48,targets=512,gain=.18,sources=4096,existing=c.b);initial=k.state();rows=read_split(d/'dataset20','train',10,25265);probes=read_split(d/'dataset20','test',10,25266);out={'scope':'500k scale smoke test: 4 learning scenes, 2 held-out scenes under learned and disabled paths; 4096 sensory receptors and 512 targets; repeated sensor encoding stimulates broad visual population. Not full learning or learned concepts at scale. Parent weights V21/V23/V24 checked exactly.','train':[],'probe':[]}
 def write():
  out.update(elapsed_s=time.monotonic()-start,physical=c.b.summary(),structural=k.stats(),parent_exact=c.parent_exact(),v24_exact=bool(np.array_equal(prev,c.weights())));a.output.write_text(json.dumps(out,indent=2)+'\n')
 for r in rows[:4]:
  src,sp,v,al=k.trial(stimulus(r),learn=True,disable=True,novelty=.94,rest=0,wide=True);out['train'].append({'id':r['id'],'allocation':al,'source_active':int((src>0).sum()),'stats':k.stats()});print('train',out['train'][-1],flush=True);write()
 state=k.state();out['changed_contacts']=int((initial[0]!=state[0]).sum());np.savez_compressed(a.save,pre=state[0],weights=state[1],uses=state[2],source_ids=k.src,target_ids=k.dst,cells=500000,seed=42,fan=48,targets=512)
 for r in probes[:2]:
  for disabled in (False,True):
   src,sp,v,_=k.trial(stimulus(r),disable=disabled,wide=False);out['probe'].append({'id':r['id'],'disabled':disabled,'source_active':int((src>0).sum()),'target_spikes':int(sp.sum()),'target_active':int((sp>0).sum()),'mean_mV':float(v.mean())});print('probe',out['probe'][-1],flush=True);write()
 k.lib.concept_enable(0);c.lib.multi_enable(1);c.lib.configure(1,1);c.setlinks();c.reset();gold=[0]
 for m in z['mappings']:gold.append(int(m[gold[-1]]))
 y=c.b.advance(c.pulse([(0,0)],partial=24,seed=242000),steps=25)+c.b.advance(steps=130);pred=[winner(s) for s in c.counts(y)];out['v24_regression']={'expected':gold,'prediction':pred,'all_correct':gold==pred};write();print('regression',out['v24_regression'],flush=True)
 assert out['parent_exact'] and out['v24_exact'] and out['physical']['invalid_compartment_steps']==0
if __name__=='__main__':main()
