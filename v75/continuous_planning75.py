"""Original V44 planner, new graph combining cycle, branch, and self-loop.
Only external current-state and goal cues allowed in inference, no resets.
Training and initialization retain original protocol; scoring independent.
"""
import argparse,json,sys,os,time
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=a.root.resolve();sys.path.insert(0,str(root));from bench43 import restore,bank_weights,Inner,sha
from score43 import score
# Fixed world and queries defined before inference, not modified by responses.
world=dict(seed=7510,name='cycle_branch_self_loop',observations=[[0,0,1],[0,1,2],[1,0,3],[2,0,3],[3,0,0],[3,1,4],[4,0,4]],queries=[[0,4],[3,1],[4,0],[0,2],[2,2],[1,4],[0,4],[4,4]])
t=time.monotonic();g,meta=restore(root/'parent42/final',root/'parent42/parent4106.json');banks=meta['banks'];oldp,oldw=g.export();bank0=bank_weights(g);nold=len(meta['links']);used=set(sum(banks.values(),[]));allocation=[k for k in range(0,g.groups,5) if k not in used][:74];assert len(allocation)==74
model=Inner(world['seed'],existing=g,allocation=allocation);rows=[];observations=[]
def save():
 pp,w=g.export();mask=pp[:,2]<nold;r=dict(world=world['name'],observations=observations,rows=rows,retention=[],old_graph_exact=bool(np.array_equal(oldp,pp[mask]) and np.array_equal(oldw,w[mask])),old_bank_exact=bool(np.array_equal(bank0,bank_weights(g))),contacts=len(w),physical=g.b.summary(),elapsed_s=time.monotonic()-t);a.output.write_text(json.dumps(dict(world=world,raw=r),ensure_ascii=False,indent=2)+'\n')
for s,act,d in world['observations']:
 z=model.observe(s,act,d);observations.append(dict(s=s,a=act,outcome=d,**z))
print('trained',observations,flush=True);save()
# Physical idle time only, no reset after final observation.
model.mode([]);g.advance([],190)
for mode in ('continuous','isolated'):
 for s,goal in world['queries']:
  start=g.b.summary()['simulated_ms'];z=model.speak(s,goal,reset=mode=='isolated');rows.append(dict(stage='test',query=[s,goal],cut='none',mode=mode,t0=start,t1=g.b.summary()['simulated_ms'],**z));save();print(mode,s,goal,z['selected'],z['predicted'],z['token_ids'],flush=True)
