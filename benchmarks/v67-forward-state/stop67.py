"""Physical terminal-state veto. Terminal predictions inhibit all route
relays; the graph, not the host, recognizes the demonstrated terminal states.
Scope: two engineered terminal classes in the finite V61 world.
"""
import argparse,json,shutil
from pathlib import Path
from collections import Counter
import numpy as np
import restore65 as r
import unify61 as u

def build(a):
 x,man=r.load(a.cp);e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=x;g=e.g;l=e.l
 src=[int(p.pred[z]) for z in (0,2)];dst=[int(z) for row in man['cycle67_relays'] for z in row]
 pp,ww=g.export();k=g.link(src,dst,1);p.links.append(k)
 for s in src:
  assert l.relay29(s,k,a.relay)==0
  for t in dst:
   for _ in range(a.repeats):assert l.fixed34(k,s,t,a.gain,0,1)==0
 # Long-decay inhibition is local to the new relay circuit, never global.
 if a.tau>0:
  import ctypes as ct
  l.mark_auto36.argtypes=[ct.c_int,ct.c_float];l.mark_auto36.restype=ct.c_int;assert l.mark_auto36(k,a.tau)==0
 p1,w1=g.export();key=lambda p,w:Counter(tuple(x)+(int(y),) for x,y in zip(p,w.view(np.uint32)));assert not key(pp,ww)-key(p1,w1)
 p.mode(paths+active+inh+[k]);cp=a.out/'checkpoint';h=u.save_native(e,cp);shutil.copy2(a.cp/'steps.json',cp/'steps.json');h['steps.json']=u.tr.sha(cp/'steps.json');assert all(h[n]==man['files'][n] for n in ['base.bin','chem.bin','bank.bin','steps.json'])
 man.update(files=h,extra_cognitive_links=man['extra_cognitive_links']+[k],cycle67_stop_link=k,cycle67_stop_params=[a.gain,a.relay,a.repeats,a.tau],graph_contacts=len(w1),cognitive_contacts=man['cognitive_contacts']+len(w1)-len(ww),parent_manifest_sha256=u.tr.sha(a.cp/'manifest.json'));u.tr.dump(cp/'manifest.json',man);print('TERMINAL_VETO',k,'contacts',len(w1)-len(ww),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gain',type=float,default=36.);p.add_argument('--relay',type=float,default=.4);p.add_argument('--repeats',type=int,default=2);p.add_argument('--tau',type=float,default=20.);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);build(a)
