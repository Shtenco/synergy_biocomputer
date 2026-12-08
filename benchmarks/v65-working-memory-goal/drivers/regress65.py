"""Eight independent-reset historical probes and lexical/predictive controls.
All cues are truncated to 3 ms in the speech/planning probes. No preselected
intermediate responses. These are related probes, not unseen language tasks.
"""
import argparse,json
from pathlib import Path
import numpy as np
import restore65 as r
import recover65 as rec
import unify61 as u
import direct_restore61 as dr
import explore61 as ex

def main(a):
 a.out.mkdir(parents=True,exist_ok=False);x,man=r.load(a.cp);e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=x;g=e.g
 s,edges,goals=u.world();cases=[(i,s[0]) for i in range(4)]+[(0,s[1]),(1,s[2]),(2,s[1]),(3,s[2])];rows=[]
 for i,c in cases[a.start:a.stop]:
  z=rec.trace_probe(e,d,p,active,inh,paths,period,w2,hold,outgoal,i,c);rows.append(z);u.tr.dump(a.out/'rows.json',dict(rows=rows,physical=g.b.summary()));print('REGRESS',i,c,z['two_exact'],z['strict_silent'],z['current_spikes_after_pulse'],flush=True)
 if a.controls:
  pred=[dict(action=k,expected=[v],got=p.predict(0,k)) for k,v in [(0,1),(1,3)]];exhausted=ex.explore(e,p,nov,comp,0,{(0,0):1,(0,1):3});p.mode(paths+active+inh);lex=u.lexical(e,d['probe_ids']);ref=json.loads((dr.ROOT/'structure/summary.json').read_text())['lexical_before'];res=dict(predictions=pred,exhausted=exhausted,lexical=lex,lexical_exact=sum(x==y for x,y in zip(lex,ref)),physical=g.b.summary());u.tr.dump(a.out/'controls.json',res);print('CONTROLS',res['lexical_exact'],pred,exhausted['action'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=8);p.add_argument('--controls',action='store_true');main(p.parse_args())
