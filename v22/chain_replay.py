"""Reconstruction, NOT the missing historical V10 two-hop source.
Use two independently saved physical V9 synaptic memories. An external
interface routes the first unique spiking winner as a cue to the second.
No mapping is used for inference; mappings in checkpoint_results are for scoring only.
"""
import argparse,base64,hashlib,io,json,sys,time
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('v9',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--topologies',nargs='+',type=int,default=[205,206,207]);a=p.parse_args();d=a.v9.resolve();sys.path.insert(0,str(d));from checkpoint import build,step,topology_hash
bundle={r['name']:r for r in json.loads((d/'checkpoint_bundle.json').read_text())};hist=json.loads((d/'checkpoint_results.json').read_text());rows=[];start=time.monotonic()
for topo in a.topologies:
 net,mask=build(topo);records=[r for r in hist if r['topology']==topo];states=[]
 for ep,r in enumerate(records):
  item=bundle[f'top{topo}_ep{ep}.npz'];data=base64.b64decode(item['base64'],validate=True);assert hashlib.sha256(data).hexdigest()==item['sha256']
  with np.load(io.BytesIO(data),allow_pickle=False) as z:
   assert str(z['topology'])==topology_hash(net,mask);states.append(z['fast'].copy())
 # Cache only *measured* per-cue physical readout from each immutable state.
 # No ground truth is consulted in obtaining predictions. This means subsequent
 # chain scoring is a host-routed composition of actual physical responses,
 # not a simultaneous in-network chain. Zero state is measured, not assumed.
 measured=[]
 for ep,s in enumerate(states):
  rr=[]
  for cue in range(3):
   _,v=step(net,mask,s,cue);assert v['finite'] and not v['invalid'];rr.append(v)
  measured.append(rr)
 zero=[]
 for cue in range(3):
  _,v=step(net,mask,np.zeros_like(states[0]),cue);assert v['finite'] and not v['invalid'];zero.append(v)
 def compose(first,second,x):
  mid=first[x]['pred'];return None if mid is None else second[mid]['pred']
 for i,A in enumerate(records):
  j=(i+1)%len(records);B=records[j]
  for x in range(3):
   gold=B['mapping'][A['mapping'][x]];p1=compose(measured[i],measured[j],x);p2=compose(zero,measured[j],x);p3=compose(measured[i],zero,x)
   rows.append({'topology':topo,'ep_a':i,'ep_b':j,'key':x,'expected':gold,'first_spikes':measured[i][x]['spikes'],'first_pred':measured[i][x]['pred'],'pred':p1,'erase_a':p2,'erase_b':p3})
 out={'scope':'Host-routed composition of two frozen, original V9 physical conductance memories; explicit key encoding, diagnostic spike winner, independent resets. Not simultaneous neural chaining or open-domain transfer. Original missing V10 experiment not recovered.','n':len(rows),'correct':sum(r['pred']==r['expected'] for r in rows),'erased_a_correct':sum(r['erase_a']==r['expected'] for r in rows),'erased_b_correct':sum(r['erase_b']==r['expected'] for r in rows),'abstain':sum(r['pred'] is None for r in rows),'elapsed_s':time.monotonic()-start,'rows':rows};a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(topo,{k:v for k,v in out.items() if k!='rows'},flush=True)
