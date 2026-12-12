"""V79 continuous exploration on the final integrated native network.
Reuses V61 native novelty links, inhibitory competition and visit34 plasticity.
Host provides initial position cue for each episode and the environment's
observed outcome after an action. It never selects an action or goal.
One initial reset, then a continuous physical clock. No adapt34 rewrite of
historical predictive memory; visits alone update native novelty contacts.
This is finite-choice exploration, not endogenous invention of goals.
"""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import expand76 as ex, migrate62 as m, unify61 as u

def main(a):
    a.out.mkdir(parents=True,exist_ok=False)
    m.ENG=m.R/'engine/deep_v76.so';m.SRC=m.R/'engine/deep_v76.cpp'
    x,man=ex.load(a.cp);e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=x;g=e.g;l=g.lib
    l.configure(0,1);l.enable31(0)
    pp,ww=g.export()
    def sums():
        z,w=g.export()
        return [float(w[z[:,2]==k].sum()) for k in nov]
    init=sums()
    # Different deterministic environment from V61. All outcomes are external observations, not candidate goals.
    rng=random.Random(a.seed);env={(s,b):rng.randrange(5) for s in range(5) for b in range(2)}
    for s in range(5):
        if env[s,0]==env[s,1]:env[s,1]=(env[s,0]+1)%5
    states=[s for s in range(5) if sum(init[2*s:2*s+2])>0]
    order=[0]+[s for s in states if s!=0 for _ in range(3)]
    rows=[];g.reset();p.mode(nov+comp+p.fm+p.cmp)
    def save():
        q,z=g.export();mask=~np.isin(pp[:,2],nov);mask2=~np.isin(q[:,2],nov)
        out=dict(scope=__doc__,cursor=man['cursor'],seed=a.seed,initial_novelty_sums=init,final_novelty_sums=sums(),order=order,env=[[s,b,t] for (s,b),t in env.items()],rows=rows,other_graph_exact=bool(np.array_equal(pp[mask],q[mask2]) and np.array_equal(ww[mask],z[mask2])),physical=g.b.summary())
        u.tr.dump(a.out/'result.json',out)
    for current in order:
        t0=g.b.summary()['simulated_ms'];g.advance([],a.idle)
        before=sums();choice=None;trace=[];counts_total=np.zeros(10,int)
        for step in range(5,101,5):
            r=g.advance([int(p.current[current])] if step<=30 else [],5)
            counts=p.counts(r,p.motor.ravel());counts_total+=counts
            trace.append([step,counts.tolist()])
            hits=np.flatnonzero(counts>=8).tolist()
            if hits:
                if len(hits)==1 and hits[0]//2==current:
                    choice=hits[0]%2;l.capture34()
                break
        visited=0;actual=[];error=[];target=None
        if choice is not None:
            target=env[current,choice];g.advance([],60)
            r=g.advance([int(p.actual[target])],40);actual=p.counts(r,p.actual).tolist();error=p.counts(r,p.error).tolist()
            visited=int(l.visit34())
        after=sums()
        expected=[b for b in range(2) if before[2*current+b]>0]
        exact=(choice in expected and visited>0 and after[2*current+choice]==0) if expected else choice is None
        row=dict(current=current,action=choice,target=target,actual=actual,error=error,visited_contacts=visited,novel_actions_before=expected,exact=bool(exact),before=before,after=after,trace=trace,counts=counts_total.tolist(),t0=t0,t1=g.b.summary()['simulated_ms'])
        rows.append(row);save();print('VISIT',current,expected,choice,visited,exact,flush=True)
    save();print('TOTAL',sum(x['exact'] for x in rows),len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=7901);p.add_argument('--idle',type=int,default=600);main(p.parse_args())
