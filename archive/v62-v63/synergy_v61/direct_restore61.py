"""Load the final joint V61 state directly, without intermediate binary snapshots."""
import argparse,json,os
from pathlib import Path
import unify61 as u
import gate61 as g61
import isolate61 as iso
import explore61 as ex
ROOT=Path(__file__).resolve().parent

def restore(root=ROOT):
 parent=root/'joint';iso_cp=root/'isolated/checkpoint';final=root/'explore/checkpoint';d=json.loads((parent/'allocation.json').read_text());m0=json.loads((parent/'checkpoint/manifest.json').read_text());m1=json.loads((iso_cp/'manifest.json').read_text());m=json.loads((final/'manifest.json').read_text())
 assert u.tr.sha(parent/'allocation.json')==m0['allocation_sha256'];assert u.tr.sha(u.ENGINE)==m0['engine_sha256'] and u.tr.sha(u.SOURCE)==m0['source_sha256'];assert u.tr.sha(parent/'checkpoint/manifest.json')==m1['base_checkpoint_manifest_sha256'];assert u.tr.sha(iso_cp/'manifest.json')==m['base_checkpoint_manifest_sha256'];assert u.tr.sha(Path(iso.__file__))==m1['driver_sha256'] and u.tr.sha(Path(g61.__file__))==m1['gate_sha256'] and u.tr.sha(Path(ex.__file__))==m['driver_sha256'];assert all(u.tr.sha(final/k)==v for k,v in m['files'].items())
 e,_=u.setup(False)
 for w in d['lexical_link_order']:e.link(w)
 p,mem,phase,inh,paths,period,w2,hold,outgoal=u.make(e,d,True);active,inh,meta=iso.extend(e,d,p,phase,inh,hold,outgoal,w2,period);assert meta==m1['meta'];nov,comp,cortex=ex.extension(e,p);assert (nov,comp,cortex)==(m['novelty_links'],m['competition_links'],m['cortex_links'])
 for name,(_,fn) in u.tr.FILES.items():u.tr.check(getattr(e.l,fn)(os.fsencode(final/name)),fn)
 return e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp

def main(a):
 a.out.mkdir(parents=True,exist_ok=False);e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=restore();h=u.save_native(e,a.out/'roundtrip');m=json.loads((ROOT/'explore/checkpoint/manifest.json').read_text());exact={k:v==m['files'][k] for k,v in h.items()};print('DIRECT ROUNDTRIP',exact,flush=True);u.tr.dump(a.out/'roundtrip.json',exact);assert all(exact.values())
 if a.probe:
  s,_,_=u.world();row=g61.probe(e,d,p,active,inh,paths,period,w2,hold,outgoal,1,s[0]);u.tr.dump(a.out/'probe.json',row);assert row['two_exact'] and row['strict_silent']
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--probe',action='store_true');main(a.parse_args())
