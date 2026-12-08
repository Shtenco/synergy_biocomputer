"""V63: add uniform EOS-triggered native inhibitory contacts. No solver change.
Training checkpoint is immutable; candidate changes only graph contacts. Eight
historical probes are a tuning set, not independent validation.
"""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import run62 as r
import migrate62 as m
import unify61 as u
import gate61 as gate

def run(a):
 a.out.mkdir(parents=True,exist_ok=False)
 e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=r.load(a.cp);g=e.g;l=e.l
 old=json.loads((a.cp/'manifest.json').read_text());k=old['terminal_link'];before_p,before_w=g.export();before_contacts=len(before_w)
 for j in p.word:
  for _ in range(a.extra):assert l.fixed34(k,int(w2[2]),int(j),36.,0,1)==0
 after_p,after_w=g.export()
 # Existing contacts and weights unchanged as a multiset, including duplicates.
 def counts(pp,ww):
  from collections import Counter
  return Counter(tuple(x)+ (int(y),) for x,y in zip(pp,ww.view(np.uint32)))
 assert not counts(before_p,before_w)-counts(after_p,after_w)
 cp=a.out/'checkpoint';hashes=u.save_native(e,cp);shutil.copy2(a.cp/'steps.json',cp/'steps.json');hashes['steps.json']=u.tr.sha(cp/'steps.json')
 assert all(hashes[x]==old['files'][x] for x in ('base.bin','chem.bin','bank.bin','steps.json'))
 old.update(files=hashes,terminal_repeats=old['terminal_repeats']+a.extra,graph_contacts=len(after_w),cognitive_contacts=old['cognitive_contacts']+len(after_w)-before_contacts,parent_manifest_sha256=u.tr.sha(a.cp/'manifest.json'));u.tr.dump(cp/'manifest.json',old)
 s,edges,goals=u.world();cases=[(i,s[0]) for i in range(4)]+[(0,s[1]),(1,s[2]),(2,s[1]),(3,s[2])];rows=[]
 for i,c in cases:
  rows.append(gate.probe(e,d,p,active,inh,paths,period,w2,hold,outgoal,i,c));u.tr.dump(a.out/'rows.json',dict(rows=rows,physical=g.b.summary(),extra=a.extra,added_contacts=len(after_w)-before_contacts))
 print('QUENCH',sum(z['two_exact'] for z in rows),sum(z['strict_silent'] for z in rows),len(rows),'new contacts',len(after_w)-before_contacts,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--extra',type=int,default=2);run(p.parse_args())
