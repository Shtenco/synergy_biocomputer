"""Native visit34 exploratory action selection on the V61.3 joint state.
The environment responds to a physically selected action; no host policy,
no shortest-path search. Mode selection and observation timing are scripted.
"""
import argparse,ctypes as ct,json,os
from pathlib import Path
import numpy as np
import unify61 as u
import gate61 as g61
import isolate61 as iso

def restore(parent,checkpoint):
 d=json.loads((parent/'allocation.json').read_text());m=json.loads((checkpoint/'manifest.json').read_text());assert all(u.tr.sha(checkpoint/k)==v for k,v in m['files'].items());assert u.tr.sha(parent/'checkpoint/manifest.json')==m['base_checkpoint_manifest_sha256'];assert u.tr.sha(Path(iso.__file__))==m['driver_sha256'];assert u.tr.sha(Path(g61.__file__))==m['gate_sha256'];e,_=u.setup(False)
 for w in d['lexical_link_order']:e.link(w)
 p,mem,phase,inh,paths,period,w2,hold,outgoal=u.make(e,d,True);active,inh,meta=iso.extend(e,d,p,phase,inh,hold,outgoal,w2,period);assert meta==m['meta']
 for name,(_,fn) in u.tr.FILES.items():u.tr.check(getattr(e.l,fn)(os.fsencode(checkpoint/name)),fn)
 return e,d,p,active,inh,paths,period,w2,hold,outgoal

def extension(e,p):
 g=e.g;l=e.l;l.auxiliary34.argtypes=[ct.c_int]*3;l.auxiliary34.restype=ct.c_int;l.visit34.argtypes=[];l.visit34.restype=ct.c_int
 nov=[];comp=[];cortex=[]
 for s in range(5):
  for a in range(2):
   motor=int(p.motor[s,a]);k=g.link([int(p.current[s])],[motor],3+12*a);p.links.append(k);nov.append(k);assert l.fixed34(k,int(p.current[s]),motor,3.,1,3+12*a)==0
   c=g.link([motor],[int(p.pred[s])],3);p.links.append(c);cortex.append(c);assert l.auxiliary34(motor,k,c)==0
   j=g.link([motor],[int(p.motor[s,1-a])],1);p.links.append(j);comp.append(j);assert l.relay29(motor,j,.65)==0;assert l.fixed34(j,motor,int(p.motor[s,1-a]),36.,0,1)==0
 return nov,comp,cortex

def explore(e,p,nov,comp,current,env):
 g=e.g;l=e.l;g.reset();p.mode(nov+comp+p.fm+p.cmp);choice=None;trace=[]
 for step in range(5,101,5):
  r=g.advance([int(p.current[current])] if step<=30 else [],5);counts=p.counts(r,p.motor.ravel());trace.append([step,counts.tolist()]);hits=np.flatnonzero(counts>=8).tolist()
  if hits:
   if len(hits)==1 and hits[0]//2==current:choice=hits[0]%2;l.capture34()
   break
 if choice is None:return dict(current=current,action=None,trace=trace,visited_contacts=0,learned=0)
 # Only the environment uses its transition map, after the action exists.
 target=env[(current,choice)];g.advance(steps=60);r=g.advance([int(p.actual[target])],40);actual=p.counts(r,p.actual).tolist();err=p.counts(r,p.error).tolist();ret=int(l.visit34());updated=int(l.adapt34(3.,3))
 return dict(current=current,action=choice,target=target,actual=actual,error=err,visited_contacts=ret,learned=updated,trace=trace)

def run(a):
 a.out.mkdir(parents=True,exist_ok=False);e,d,p,active,inh,paths,period,w2,hold,outgoal=restore(a.parent,a.checkpoint);h=u.save_native(e,a.out/'roundtrip');expected=json.loads((a.checkpoint/'manifest.json').read_text())['files'];exact={k:v==expected[k] for k,v in h.items()};u.tr.dump(a.out/'roundtrip.json',exact);print('ROUNDTRIP',exact,flush=True);assert all(exact.values())
 if a.mode=='regression':
  s,edges,goals=u.world();cases=[(i,s[0]) for i in range(4)]+[(0,s[1]),(1,s[2]),(2,s[1]),(3,s[2])];rows=[]
  for i,c in cases[a.start:a.stop]:rows.append(g61.probe(e,d,p,active,inh,paths,period,w2,hold,outgoal,i,c));u.tr.dump(a.out/'rows.json',dict(rows=rows,physical=e.g.b.summary()))
  return
 nov,comp,cortex=extension(e,p);pp,pw=e.g.export();oldbase=e.g.b.local();oldbridge=e.g.b.bridge();oldh=u.link_bytes(a.checkpoint/'graph.bin');env={(0,0):1,(0,1):3};rows=[]
 for _ in range(3):
  row=explore(e,p,nov,comp,0,env);rows.append(row);print('EXPLORE',{k:v for k,v in row.items() if k!='trace'},flush=True);u.tr.dump(a.out/'rows.json',rows)
 # Keep a new world memory in the same native state. No host selection of an
 # action; the only external source of targets is the environment response.
 e.g.reset();p.mode(paths+active+inh);hashes=u.save_native(e,a.out/'checkpoint');h2=u.link_bytes(a.out/'checkpoint/graph.bin');pp2,pw2=e.g.export();lexn=len(d['lexical_link_order']);mask=pp[:,2]<lexn;mask2=pp2[:,2]<lexn
 summary=dict(rows=rows,unique_actions=sorted({r['action'] for r in rows if r['action'] is not None}),novelty_exhausted=rows[-1]['action'] is None,learned=sum(r['learned'] for r in rows),lexical_stats_exact=sum(x==y for x,y in zip(oldh[:lexn],h2[:lexn])),lexical_weights_exact=bool(np.array_equal(pp[mask],pp2[mask2]) and np.array_equal(pw[mask],pw2[mask2])),base_weights_exact=bool(np.array_equal(oldbase,e.g.b.local())),bridge_weights_exact=bool(np.array_equal(oldbridge,e.g.b.bridge())),contacts=len(pw2),physical=e.g.b.summary(),checkpoint=hashes)
 u.tr.dump(a.out/'summary.json',summary);u.tr.dump(a.out/'checkpoint/manifest.json',dict(files=hashes,base_checkpoint_manifest_sha256=u.tr.sha(a.checkpoint/'manifest.json'),driver_sha256=u.tr.sha(Path(__file__)),novelty_links=nov,competition_links=comp,cortex_links=cortex));print('FINAL',{k:v for k,v in summary.items() if k!='rows'},flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['regression','explore']);a.add_argument('--parent',type=Path,default=Path('joint'));a.add_argument('--checkpoint',type=Path,default=Path('isolated/checkpoint'));a.add_argument('--out',type=Path,required=True);a.add_argument('--start',type=int,default=0);a.add_argument('--stop',type=int,default=4);run(a.parse_args())
