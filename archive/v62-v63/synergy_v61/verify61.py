"""Fresh process restoration and mixed-state regression for V61-R."""
import argparse,json,os
from pathlib import Path
import numpy as np
import unify61 as u
import gate61 as g61

def restore(parent,checkpoint):
 d=json.loads((parent/'allocation.json').read_text());m=json.loads((checkpoint/'manifest.json').read_text());assert all(u.tr.sha(checkpoint/k)==v for k,v in m['files'].items());assert u.tr.sha(parent/'checkpoint/manifest.json')==m['base_checkpoint_manifest_sha256'];assert u.tr.sha(Path(g61.__file__))==m['driver_sha256'];e,_=u.setup(False)
 for w in d['lexical_link_order']:e.link(w)
 p,memory,phase,inhibit,paths,period,w2,hold,outgoal=u.make(e,d,True);active,meta=g61.extend(e,p,phase,inhibit,hold,outgoal,w2,period,m['gain'],m['meta']['long_stop']);assert meta==m['meta']
 for name,(_,fn) in u.tr.FILES.items():u.tr.check(getattr(e.l,fn)(os.fsencode(checkpoint/name)),fn)
 return e,d,p,active,inhibit,paths,period,w2,hold,outgoal

def main(a):
 a.out.mkdir(parents=True,exist_ok=False);e,d,p,active,inhibit,paths,period,w2,hold,outgoal=restore(a.parent,a.checkpoint);g=e.g;h=u.save_native(e,a.out/'roundtrip');expected=json.loads((a.checkpoint/'manifest.json').read_text())['files'];exact={k:v==expected[k] for k,v in h.items()};u.tr.dump(a.out/'roundtrip.json',exact);print('ROUNDTRIP',exact,flush=True);assert all(exact.values())
 s,edges,goals=u.world();cases=[(i,s[0]) for i in range(4)]+[(0,s[1]),(1,s[2]),(2,s[1]),(3,s[2])];rows=[]
 for i,current in cases[a.start:a.stop]:
  row=g61.probe(e,d,p,active,inhibit,paths,period,w2,hold,outgoal,i,current);rows.append(row);u.tr.dump(a.out/'rows.json',dict(rows=rows,physical=g.b.summary()))
 p.mode(paths+active+inhibit);rowslex=u.lexical(e,d['probe_ids']);base=json.loads((a.parent.parent/'structure/summary.json').read_text())['lexical_before'];print('LEXICAL',rowslex,'exact',sum(x==y for x,y in zip(rowslex,base)),flush=True)
 # Shared punctuation from the corpus with no goal context: report false
 # cognitive activations rather than concealing cross-talk.
 g.reset();rr=[];cbank=np.array([*w2,*outgoal]);c=np.zeros(len(cbank),int);r0=np.zeros(len(e.post),int)
 for step in range(5,361,5):
  r=g.advance([e.pre[e.ix['иначе']]] if step<=30 else [],5);c+=p.counts(r,cbank);r0+=r[g.e[e.post]].sum(1).astype(int)
  rr.append([step,c.tolist()])
 negative=dict(lexical_hits=[e.voc[v] for v in np.flatnonzero(r0>=4)],unexpected_cognition=np.flatnonzero(c>=4).tolist(),counts=c.tolist())
 print('MIXED PUNCTUATION CONTROL',negative,flush=True);u.tr.dump(a.out/'mixed.json',dict(lexical=rowslex,lexical_exact=sum(x==y for x,y in zip(rowslex,base)),negative=negative,physical=g.b.summary()))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--parent',type=Path,default=Path('joint'));a.add_argument('--checkpoint',type=Path,default=Path('gated_long/checkpoint'));a.add_argument('--out',type=Path,required=True);a.add_argument('--start',type=int,default=0);a.add_argument('--stop',type=int,default=4);main(a.parse_args())
