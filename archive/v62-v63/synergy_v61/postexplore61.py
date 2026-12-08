"""Restore full V61 exploration state, confirm retention and new predictions."""
import argparse,json,os
from pathlib import Path
import unify61 as u
import gate61 as g61
import explore61 as ex

def restore(parent,isolated,checkpoint):
 e,d,p,active,inh,paths,period,w2,hold,outgoal=ex.restore(parent,isolated);m=json.loads((checkpoint/'manifest.json').read_text());assert all(u.tr.sha(checkpoint/k)==v for k,v in m['files'].items());assert u.tr.sha(isolated/'manifest.json')==m['base_checkpoint_manifest_sha256'];assert u.tr.sha(Path(ex.__file__))==m['driver_sha256'];nov,comp,cortex=ex.extension(e,p);assert (nov,comp,cortex)==(m['novelty_links'],m['competition_links'],m['cortex_links'])
 for name,(_,fn) in u.tr.FILES.items():u.tr.check(getattr(e.l,fn)(os.fsencode(checkpoint/name)),fn)
 return e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp

def run(a):
 a.out.mkdir(parents=True,exist_ok=False);e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=restore(a.parent,a.isolated,a.checkpoint);h=u.save_native(e,a.out/'roundtrip');expected=json.loads((a.checkpoint/'manifest.json').read_text())['files'];exact={k:v==expected[k] for k,v in h.items()};print('ROUNDTRIP',exact,flush=True);u.tr.dump(a.out/'roundtrip.json',exact);assert all(exact.values())
 s,edges,goals=u.world();cases=[(i,s[0]) for i in range(4)]+[(0,s[1]),(1,s[2]),(2,s[1]),(3,s[2])];rows=[]
 for i,current in cases[a.start:a.stop]:
  rows.append(g61.probe(e,d,p,active,inh,paths,period,w2,hold,outgoal,i,current));u.tr.dump(a.out/'rows.json',dict(rows=rows,physical=e.g.b.summary()))
 if a.controls:
  predictions=[]
  for action,expected in [(0,1),(1,3)]:
   got=p.predict(0,action);predictions.append(dict(action=action,expected=[expected],got=got,correct=got==[expected]));print('NEW PREDICTION',predictions[-1],flush=True)
  exhausted=ex.explore(e,p,nov,comp,0,{(0,0):1,(0,1):3});print('RESTORED EXPLORATION EXHAUSTED',exhausted['action'] is None,flush=True)
  p.mode(paths+active+inh);lex=u.lexical(e,d['probe_ids']);expected=json.loads((a.parent.parent/'structure/summary.json').read_text())['lexical_before'];print('LEXICAL',lex,'exact',sum(x==y for x,y in zip(lex,expected)),flush=True);u.tr.dump(a.out/'controls.json',dict(predictions=predictions,exhausted=exhausted,lexical=lex,lexical_exact=sum(x==y for x,y in zip(lex,expected)),physical=e.g.b.summary()))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--parent',type=Path,default=Path('joint'));a.add_argument('--isolated',type=Path,default=Path('isolated/checkpoint'));a.add_argument('--checkpoint',type=Path,default=Path('explore/checkpoint'));a.add_argument('--out',type=Path,required=True);a.add_argument('--start',type=int,default=0);a.add_argument('--stop',type=int,default=4);a.add_argument('--controls',action='store_true');run(a.parse_args())
