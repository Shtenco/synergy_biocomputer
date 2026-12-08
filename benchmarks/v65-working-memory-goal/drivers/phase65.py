"""Earlier phase quenching: the physical first-clause boundary, rather than
only the final EOS, inhibits completed first-clause word ensembles.
All original contacts remain in place; no solver modification.
"""
import argparse,json,shutil
from pathlib import Path
from collections import Counter
import restore65 as r
import unify61 as u
import migrate62 as m
import direct_restore61 as dr

def main(a):
 a.out.mkdir(parents=True,exist_ok=False);x,man=r.load(a.cp);e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=x;g=e.g;l=e.l
 old=int(json.loads((dr.ROOT/'isolated/checkpoint/manifest.json').read_text())['meta']['boundary']);boundary=int(m.GM[old]);assert boundary not in e.pre+e.post
 pp,ww=g.export();k=g.link([boundary],list(map(int,p.word)),1);p.links.append(k);assert l.relay29(boundary,k,a.relay)==0
 for j in p.word:
  for _ in range(a.repeats):assert l.fixed34(k,boundary,int(j),36.,0,1)==0
 p1,w1=g.export();key=lambda p,w:Counter(tuple(x)+(int(y),) for x,y in zip(p,w.view('uint32')));assert not key(pp,ww)-key(p1,w1)
 p.mode(paths+active+inh+[k]);cp=a.out/'checkpoint';h=u.save_native(e,cp);shutil.copy2(a.cp/'steps.json',cp/'steps.json');h['steps.json']=u.tr.sha(cp/'steps.json');assert all(h[n]==man['files'][n] for n in ['base.bin','chem.bin','bank.bin','steps.json']);man.update(files=h,extra_cognitive_links=man['extra_cognitive_links']+[k],phase_quench_link=k,phase_boundary=boundary,phase_repeats=a.repeats,phase_relay=a.relay,graph_contacts=len(w1),cognitive_contacts=man['cognitive_contacts']+len(w1)-len(ww),parent_manifest_sha256=u.tr.sha(a.cp/'manifest.json'));u.tr.dump(cp/'manifest.json',man);print('PHASE',boundary,'new contacts',len(w1)-len(ww),'checkpoint',cp,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--repeats',type=int,default=2);p.add_argument('--relay',type=float,default=.8);main(p.parse_args())
