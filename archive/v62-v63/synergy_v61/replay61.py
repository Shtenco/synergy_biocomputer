"""Full final-state regression without re-teaching or intermediate binaries."""
import argparse,json
from pathlib import Path
import numpy as np
import direct_restore61 as dr
import gate61 as g61
import explore61 as ex
import unify61 as u

def main(a):
 a.out.mkdir(parents=True,exist_ok=False);e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=dr.restore();s,_,_=u.world();cases=[(i,s[0]) for i in range(4)]+[(0,s[1]),(1,s[2]),(2,s[1]),(3,s[2])];rows=[]
 for i,current in cases[a.start:a.stop]:
  rows.append(g61.probe(e,d,p,active,inh,paths,period,w2,hold,outgoal,i,current));u.tr.dump(a.out/'rows.json',dict(rows=rows,physical=e.g.b.summary()))
 if a.controls:
  pred=[dict(action=k,expected=[v],got=p.predict(0,k)) for k,v in [(0,1),(1,3)]];exhausted=ex.explore(e,p,nov,comp,0,{(0,0):1,(0,1):3});p.mode(paths+active+inh);lex=u.lexical(e,d['probe_ids']);ref=json.loads((dr.ROOT/'structure/summary.json').read_text())['lexical_before'];u.tr.dump(a.out/'controls.json',dict(predictions=pred,exhausted=exhausted,lexical=lex,lexical_exact=sum(a==b for a,b in zip(lex,ref))))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--start',type=int,default=0);a.add_argument('--stop',type=int,default=8);a.add_argument('--controls',action='store_true');main(a.parse_args())
