"""Native cross-inhibition of route release ensembles, no changes to old contacts.
Candidate activity inhibits release of the opposite branch before EOS.
The circuit is fixed, not a proof of learned general route transfer.
"""
import argparse,json,shutil
from pathlib import Path
from collections import Counter
import numpy as np
import restore65 as r
import unify61 as u

def build(a):
 x,man=r.load(a.cp);e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=x;g=e.g;l=e.l
 bank=man['candidate_goal_groups'];relays=man['cycle67_relays'];pp,ww=g.export()
 k=g.link([int(bank[0]),int(bank[2]),int(relays[0][0]),int(relays[1][0])],[int(relays[0][0]),int(relays[1][0])],1);p.links.append(k)
 for z,other in [(0,1),(1,0)]:
  src=bank[2*z];dst=relays[other][0]
  assert l.relay29(int(src),k,a.relay)==0
  for _ in range(a.repeats):assert l.fixed34(k,int(src),int(dst),a.gain,0,1)==0
  if a.mutual:
   src=relays[z][0];assert l.relay29(int(src),k,a.relay)==0
   for _ in range(a.repeats):assert l.fixed34(k,int(src),int(dst),a.gain,0,1)==0
 p1,w1=g.export();key=lambda p,w:Counter(tuple(x)+(int(y),) for x,y in zip(p,w.view(np.uint32)));assert not key(pp,ww)-key(p1,w1)
 p.mode(paths+active+inh+[k]);cp=a.out/'checkpoint';h=u.save_native(e,cp);shutil.copy2(a.cp/'steps.json',cp/'steps.json');h['steps.json']=u.tr.sha(cp/'steps.json');assert all(h[n]==man['files'][n] for n in ['base.bin','chem.bin','bank.bin','steps.json'])
 man.update(files=h,extra_cognitive_links=man['extra_cognitive_links']+[k],cycle67_veto_link=k,cycle67_veto_params=[a.gain,a.relay,a.repeats,a.mutual],graph_contacts=len(w1),cognitive_contacts=man['cognitive_contacts']+len(w1)-len(ww),parent_manifest_sha256=u.tr.sha(a.cp/'manifest.json'));u.tr.dump(cp/'manifest.json',man);print('VETO',k,'contacts',len(w1)-len(ww),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gain',type=float,default=36.);p.add_argument('--relay',type=float,default=.4);p.add_argument('--repeats',type=int,default=2);p.add_argument('--mutual',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);build(a)
