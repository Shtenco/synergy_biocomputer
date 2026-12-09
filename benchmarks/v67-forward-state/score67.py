"""Independent trace reader. Scores forward state transfer and all post-EOS
spikes in the eight observed population banks. Does not control the solver.
A four-spike onset threshold is the historical V66 metric, not token accuracy.
"""
import argparse,json
from pathlib import Path
from score66 import EDGES, GOALS, oracle, order
BANKS=('current','goal','selected','pred','word','phrase2','candidate','relay')
def score(row):
 tr=row['trace'];i=row['episode'];c=row['current'];g=GOALS[i];a=oracle(c,g)[0];pred=EDGES[c,a]
 eos=[]
 for z in tr:
  if z['phrase2'][3]>=4 and (not eos or z['step']-eos[-1]>30):eos.append(z['step'])
 first=[z for z in tr if not eos or z['step']<=eos[0]+10]
 second=[z for z in tr if eos and z['step']>eos[0]+10 and (len(eos)<2 or z['step']<=eos[1]+10)]
 def ids(xs,k):return [j for t,j in order(xs,k)]
 def check(xs,src,act,dst,target):
  expected={'current':[src],'goal':[target],'selected':[2*src+act],'pred':[dst],'word':[0,1+act,3,4+dst],'phrase2':[0,1,2,4+target,3]}
  got={k:ids(xs,k) for k in expected};return all(got[k]==expected[k] for k in expected),got,expected
 first_ok,first_got,first_expected=check(first,c,a,pred,g)
 next_action=oracle(pred,g) if pred!=g else []
 second_ok=None;second_got={};second_expected={}
 if next_action:
  second_ok,second_got,second_expected=check(second,pred,next_action[0],EDGES[pred,next_action[0]],g)
  second_ok=bool(second_ok and len(eos)==2)
 terminal_eos=eos[1] if next_action and len(eos)>1 else eos[0] if eos else None
 tail=[z for z in tr if terminal_eos is not None and z['step']>terminal_eos+10]
 tail_spikes={k:sum(sum(z[k]) for z in tail) for k in BANKS}
 return dict(episode=i,position=c,initial_goal=g,first_pred=pred,first_exact=first_ok,second_expected=bool(next_action),second_exact=second_ok,first_got=first_got,first_expected=first_expected,second_got=second_got,second_target=second_expected,eos_ms=[v/10 for v in eos],post_eos_spikes=tail_spikes,strict_terminal_silence=bool(terminal_eos is not None and (not next_action or second_ok) and not any(tail_spikes.values())),no_false_second=bool(len(eos)==1 and not any(tail_spikes.values())) if not next_action else None,observed_ms=tr[-1]['step']/10)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('inputs',type=Path,nargs='+');p.add_argument('--out',type=Path,required=True);a=p.parse_args();res={str(f):[score(row) for row in json.loads(f.read_text())['rows']] for f in a.inputs};a.out.write_text(json.dumps(res,indent=2)+'\n')
 for f,rows in res.items():
  for z in rows:print(f,z['episode'],z['first_exact'],z['second_exact'],z['eos_ms'],z['strict_terminal_silence'],z['post_eos_spikes'])
