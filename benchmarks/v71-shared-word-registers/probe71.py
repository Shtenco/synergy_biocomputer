"""Independent-start probe of every trained V71 context, plus fixed untrained
pairs with both role identities present. Disable only replay, so exactly one
word is expected for a learned pair. Score shared-word bursts with the fixed
V70 criterion (>=4 spikes, gap >2 ms). No expected word is fed to the solver.
Untrained pairs test rejection, not generalization or free language.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import expand69 as ex
import unify61 as u
from roles71 import bursts

def main(a):
    a.out.mkdir(parents=True,exist_ok=False);x,m=ex.load(a.cp);e,d,p,active,inh,paths,*_=x;g=e.g;l=e.l
    ts=m['word71_triples'];prev=m['word71_prev'];cur=m['word71_current'];bus=m['word71_bus'];labels=list(bus);groups=np.array(list(bus.values()));contexts=np.array(m['word71_context_groups']);motors=np.array(m['word71_motor_groups']);known={tuple(z[:2]) for z in ts}
    positive=[dict(kind='trained',prompt=[v,w],expected=[t]) for v,w,t in ts]
    # The negative pool includes only pairs whose identities are BOTH present,
    # never a pair for which one input is absent from the physical register.
    corpus_pairs={(s[i-1],s[i]) for s in e.seqs for i in range(1,len(s))}
    neg=[(v,w) for v in sorted(prev) for w in sorted(cur) if v!=w and (v,w) not in known and (v,w) not in corpus_pairs];rng=random.Random(711728);selected=rng.sample(neg,14)
    plan=positive+[dict(kind='untrained_pair',prompt=list(z),expected=[]) for z in selected]
    u.tr.dump(a.out/'plan.json',dict(seed=711728,cursor=m['cursor'],negative_pool=len(neg),rows=plan))
    rows=[]
    for i,q in enumerate(plan[a.start:a.stop],a.start):
        g.reset();p.mode(m['word71_identity_links']+m['word71_context_links']+m['word71_motor_links']+m['word71_output_links']+m['word71_quench_links']);l.f27_enable(1)
        for k in e.links.values():l.f27_link_enable(k,1)
        trace=[]
        for step in range(5,a.steps+1,5):
            cue=prev[q['prompt'][0]] if step<=30 else cur[q['prompt'][1]] if step<=60 else None
            z=g.advance([] if cue is None else [cue],5)
            trace.append([step,z[g.e[groups]].sum(1).astype(int).tolist(),z[g.e[motors]].sum(1).astype(int).tolist(),z[g.e[contexts]].sum(1).astype(int).tolist()])
        bb=bursts(trace,labels,1);got=[z['word'] for z in bb];r=dict(i=i,**q,got=got,exact=got==q['expected'],bursts=bb,trace=trace);rows.append(r);u.tr.dump(a.out/'result.json',dict(cursor=m['cursor'],rows=rows,steps=a.steps,cut_feedback=True,physical=g.b.summary()));print('PROBE',i,q['kind'],q['prompt'],got,q['expected'],r['exact'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=28);p.add_argument('--steps',type=int,default=300);main(p.parse_args())
