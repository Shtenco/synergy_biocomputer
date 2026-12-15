"""Evaluate inter-utterance inhibition on the V35 simulator (DT=0.1 ms)."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
from inner35 import Inner, oracle

def teach(seed):
    rng = random.Random(seed)
    order = list(range(5))
    rng.shuffle(order)
    edges = {}
    for i, state in enumerate(order[:-1]):
        act = rng.randrange(2)
        edges[state, act] = order[i+1]
        if i+2 < len(order):
            edges[state, 1-act] = order[i+2]
    net = Inner(seed)
    for (s,a),t in edges.items():
        assert net.observe(s,a,t)['updated'] == 1
    return net,edges,rng

def add_pause_input(net):
    # All V35 semantic ensembles use multiples of five. Group 1 is unused.
    targets = np.unique(np.concatenate([net.selected.ravel(), net.pred, net.delaybank, net.word,
                                         net.motor.ravel(), net.state, net.hip.ravel()]))
    assert 1 not in targets and 1 not in net.current and 1 not in net.error and 1 not in net.actual
    link = net.g.link([1],list(targets),1)
    for dst in targets:
        assert net.lib.fixed34(link,1,int(dst),24.,0,1)==0
    net.links.append(link)
    return link

def pause(net,link,steps,mode):
    if mode=='off':
        net.mode([])
    elif mode in ('pause_plan','pause_speech'):
        links = net.bm if mode=='pause_plan' else net.wordpaths
        for path in links:
            net.lib.f27_link_enable(path,0)
    elif mode in ('inhibit','sham'):
        net.lib.f27_link_enable(link,int(mode=='inhibit'))
        net.g.advance([1],min(steps,40))
        steps -= min(steps,40)
    if steps:
        net.g.advance(steps=steps)

def trial(net,edges,queries,steps,mode,link):
    net.g.reset()
    rows = []
    for idx,(s,g) in enumerate(queries):
        if idx:
            pause(net,link,steps,mode)
        z=net.speak(s,g,reset=False)
        best=oracle(edges,s,g)
        if len(best)>1:
            raise ValueError("Ambiguous test cue")
        a=best[0] if best else None
        t=edges[s,a] if best else None
        gold=[0,1+a,3,4+t] if best else []
        words_ok=z['token_ids']==gold and len(set(z['times']))==len(z['times'])
        strict=words_ok and z['selected']==([2*s+a] if best else []) and z['predicted']==([t] if best else [])
        rows.append(dict(s=s,goal=g,expected=gold,strict=strict,words_ok=words_ok,**z))
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('seed',type=int);ap.add_argument('--archive',type=Path)
    ap.add_argument('--steps',nargs='+',type=int,default=[300])
    ap.add_argument('--modes',nargs='+',choices=['idle','off','inhibit','sham','pause_plan','pause_speech'],default=['idle','off','inhibit'])
    ap.add_argument('--mixed',action='store_true',help='Insert two unreachable queries in a reachable sequence')
    ap.add_argument('--queries',type=int,default=6);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    net,edges,rng=teach(a.seed)
    if a.archive:
        old=json.loads(a.archive.read_text())
        queries=[(r['s'],r['goal']) for r in old['rows'] if r['kind']=='continuous_30']
    else:
        queries=[(s,g) for s in range(5) for g in range(5) if len(oracle(edges,s,g))==1]
        rng.shuffle(queries);queries=queries[:a.queries]
        if a.mixed:
            unreachable=[(s,g) for s in range(5) for g in range(5) if s!=g and not oracle(edges,s,g)]
            rng.shuffle(unreachable)
            queries.insert(2,unreachable[0]);queries.insert(6,unreachable[1])
    link=add_pause_input(net)
    base=net.g.export()
    out=dict(seed=a.seed,dt_ms=.1,queries=queries,edges=[[s,a,t] for (s,a),t in edges.items()],runs={})
    for steps in a.steps:
        for mode in a.modes:
            key=f'{mode}_{steps}'
            rows=trial(net,edges,queries,steps,mode,link)
            out['runs'][key]=rows
            print(a.seed,key,[int(r['strict']) for r in rows],flush=True)
    out['weights_unchanged']=all(np.array_equal(x,y) for x,y in zip(base,net.g.export()))
    out['physical']=net.g.b.summary()
    a.output.write_text(json.dumps(out,ensure_ascii=False,indent=1))
if __name__=='__main__':
    main()
