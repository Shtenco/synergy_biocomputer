"""Read-only scoring of V66 counterfactual traces; never drives the solver.
Use 4 accumulated spikes per group, matching V65. A second-cycle score starts
at the first EOS+1 ms; later EOS is counted only if it follows the new goal.
The task is counterfactual replanning from fixed origin 4, not movement.
"""
import argparse,json
from pathlib import Path
import numpy as np
# Finite independently specified environment used by V61-V65.
EDGES={(4,1):3,(4,0):1,(3,1):0,(1,0):2}
GOALS=[0,2,0,2]
MAPPING={3:2,1:0}
def order(trace,key):
 if not trace:return []
 v=np.cumsum([x[key] for x in trace],axis=0);out=[]
 for i in range(v.shape[1]):
  w=np.flatnonzero(v[:,i]>=4)
  if len(w):out.append((trace[int(w[0])]['step'],i))
 return sorted(out)
def oracle(c,goal):
 dist={goal:0}
 for _ in range(5):
  for (u,a),v in EDGES.items():
   if v in dist and u not in dist:dist[u]=dist[v]+1
 return [a for (u,a),v in EDGES.items() if u==c and u in dist and v in dist and dist[u]==dist[v]+1]
def score(row):
 tr=row['trace'];i=row['episode'];c=row['current'];g=GOALS[i];a=oracle(c,g)[0];p=EDGES[c,a];target=MAPPING.get(p);eos=next((t for t,j in order(tr,'phrase2') if j==3),None)
 first=[x for x in tr if eos is None or x['step']<=eos+10];post=[x for x in tr if eos is not None and x['step']>eos+10]
 def summarize(xs):return {k:order(xs,k) for k in ('goal','selected','pred','word','phrase2','candidate','relay')}
 f=summarize(first);s=summarize(post)
 ids=lambda o,k:[j for _,j in o[k]]
 first_exact=(ids(f,'goal')==[g] and ids(f,'selected')==[2*c+a] and ids(f,'pred')==[p] and ids(f,'word')==[0,1+a,3,4+p] and ids(f,'phrase2')==[0,1,2,4+g,3])
 goal2=next((t for t,j in s['goal'] if j==target),None);eos2=next((t for t,j in s['phrase2'] if j==3 and goal2 is not None and t>goal2),None)
 # End second window at next EOS plus same 1 ms grace, or observation end.
 sec=[x for x in post if eos2 is None or x['step']<=eos2+10];s=summarize(sec)
 if target is not None:
  a2=oracle(4,target)[0];p2=EDGES[4,a2];goal_correct=ids(s,'goal')==[target];action_correct=ids(s,'selected')==[8+a2];pred_correct=ids(s,'pred')==[p2];words_correct=ids(s,'word')==[0,1+a2,3,4+p2];phrase2_correct=ids(s,'phrase2')==[0,1,2,4+target,3];second_exact=all([goal_correct,action_correct,pred_correct,words_correct,phrase2_correct,eos2 is not None]);
 else:
  a2=p2=None;goal_correct=action_correct=pred_correct=words_correct=phrase2_correct=second_exact=None
 false_second=any(ids(s,k) for k in ('goal','selected','pred','word','phrase2','relay')) if target is None else None
 tail=[x for x in tr if eos2 is not None and x['step']>eos2+10];tail_summary=summarize(tail)
 return dict(episode=i,position=c,initial_goal=g,expected_action=a,expected_pred=p,first_exact=first_exact,first_eos_ms=eos/10 if eos else None,expected_next_goal=target,expected_next_action=a2,expected_next_pred=p2,second_goal_correct=goal_correct,second_action_correct=action_correct,second_prediction_correct=pred_correct,second_words_correct=words_correct,second_clause_correct=phrase2_correct,second_exact=second_exact,second_eos_ms=eos2/10 if eos2 else None,false_second=false_second,first=f,second=s,post_second=tail_summary,observation_ms=tr[-1]['step']/10)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('inputs',type=Path,nargs='+');p.add_argument('--out',type=Path,required=True);a=p.parse_args();r={str(f):[score(x) for x in json.loads(f.read_text())['rows']] for f in a.inputs};a.out.write_text(json.dumps(r,indent=2)+'\n')
 for f,rows in r.items():
  for row in rows:print(f,{k:v for k,v in row.items() if k not in ('first','second','post_second')})
