"""Autonomous end-of-utterance inhibitory feedback pilot; no host pause timing in auto mode."""
import argparse,json,time,ctypes as ct
from pathlib import Path
import numpy as np
from probe import teach, add_pause_input, trial
from inner35 import oracle
from experiment36 import add_relay, audit

def feedback(net,bank,gain=24.,delay=5):
    # The five terminal-word ensembles drive a completion relay and its own inhibitory cells.
    # No decoder, oracle, host timer, or gold label enters this path.
    target=np.unique(np.concatenate([net.selected.ravel(),net.pred,net.delaybank,net.word,net.motor.ravel(),net.state,net.hip.ravel(),bank.ravel()]))
    a=net.g.link(net.word[4:].tolist(),[2],delay);net.links.append(a)
    for s in net.word[4:]: assert net.lib.fixed34(a,int(s),2,3.,1,delay)==0
    assert net.lib.relay29(2,a,.4)==0
    b=net.g.link([2],target.tolist(),1);net.links.append(b)
    for s in target:assert net.lib.fixed34(b,2,int(s),gain,0,1)==0
    return [a,b]

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=3562);p.add_argument('--output',type=Path,required=True);p.add_argument('--queries',type=int,default=8);p.add_argument("--fast-gaba",type=float,default=0);p.add_argument("--modes",nargs="+",choices=["idle","autonomous","external"],default=["idle","autonomous","external"]);a=p.parse_args();t=time.monotonic()
    net,edges,rng=teach(a.seed);orig=net.wordpaths.copy();link=add_pause_input(net);direct,new,bank=add_relay(net)
    for g in bank.ravel():assert net.lib.fixed34(link,1,int(g),24.,0,1)==0
    paths=[l for l in orig if l not in direct]+new
    auto=feedback(net,bank)
    if a.fast_gaba>0:
        net.lib.mark_auto36.argtypes=[ct.c_int,ct.c_float];net.lib.mark_auto36.restype=ct.c_int;assert net.lib.mark_auto36(auto[1],a.fast_gaba)==0
    queries=[(s,g) for s in range(5) for g in range(5) if len(oracle(edges,s,g))==1];rng.shuffle(queries);queries=queries[:a.queries]
    unreachable=[(s,g) for s in range(5) for g in range(5) if s!=g and not oracle(edges,s,g)];rng.shuffle(unreachable);queries.insert(2,unreachable[0]);queries.insert(6,unreachable[1])
    data=dict(seed=a.seed,cells=net.g.n,fast_gaba_ms=a.fast_gaba,queries=queries,edges=[[s,a,t] for (s,a),t in edges.items()],runs={})
    for name,mode,ls in [('idle','idle',paths),('autonomous','idle',paths+auto),('external','inhibit',paths)]:
        if name not in a.modes:continue
        net.wordpaths=ls;rows=trial(net,edges,queries,300,mode,link);d=audit(net)
        data['runs'][name]={'correct':sum(r['strict'] for r in rows),'n':len(rows),'rows':rows,'ever_active_new':int(d[7000:,1].sum())};data['physical']=net.g.b.summary();data['wall_s']=time.monotonic()-t;a.output.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');print(name,data['runs'][name]['correct'],len(rows),data['wall_s'],flush=True)
if __name__=='__main__':main()
