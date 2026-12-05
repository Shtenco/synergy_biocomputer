"""Continuous physical overwrite benchmark; no learned readout or class ID in rule."""
import sys,json,argparse,itertools
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
V8=ROOT.parent/'APEX_BIO_V8'
if not V8.exists(): V8=ROOT.parent/'v8'
sys.path.insert(0,str(V8))
from binding import build,KEY,VAL,DIS
import bio_rewrite_core as core

def make_cases(seed,n):
    rng=np.random.default_rng(seed)
    pool=[(mp,k,v,o) for mp in itertools.permutations(range(3)) for k in range(3) for v in range(3) if v!=mp[k] for o in itertools.permutations(range(3))]
    return [pool[i] for i in rng.choice(len(pool),n,replace=False)]

def protocol(net,mask,mp,k,new,order,*,depression=.95,stochastic=False,dt=.1,seed=123,mode='overwrite',key_cells=KEY,val_cells=VAL,out_cells=None,tonic=220.,delay=100.,revisions=1):
    if out_cells is None:out_cells=val_cells
    train=[(a,mp[a]) for a in order];desired=list(mp)
    for j in range(revisions):
        if mode=='no_update':break
        v=mp[k] if mode=='repeat' else (new if j%2==0 else mp[k])
        train.append((k,v));desired[k]=v
    inj=np.zeros((len(net['ty']),len(train)+6,4));windows=[]
    for i,(a,b) in enumerate(train):
        t=5+100*i;inj[key_cells[a],i]=[0,t,t+28,780.];inj[val_cells[b],i]=[0,t+12,t+40,1000.];windows.append([t,t+45])
    last=5+100*(len(train)-1)+40
    query_order=np.random.default_rng(seed).permutation(3);starts=[]
    for j,a in enumerate(query_order):
        t=last+delay+120*j;starts.append(t);inj[key_cells[a],len(train)+2*j]=[0,t,t+35,780.];inj[val_cells.ravel(),len(train)+2*j+1]=[0,t,t+65,tonic]
    r=core.simulate(net,dt=dt,duration=starts[-1]+65,background=0,stim=False,learning=False,stochastic=stochastic,noise_seed=seed,seed=seed,inj=inj,fastmask=mask,write_windows=np.array(windows),fast_gain=16.,fast_tau=3000.,fast_max=25.,depression=depression)
    queries=[]
    for a,t in zip(query_order,starts):
        sp=r['spike'][round((t+8)/dt):round((t+65)/dt),out_cells.ravel()].sum(axis=0).reshape(3,4).sum(axis=1)
        dv=r['v'][round(t+8):round(t+65),out_cells.ravel(),1:3].mean(axis=(0,2)).reshape(3,4).mean(axis=1)
        target=desired[a];unique=np.count_nonzero(sp==sp.max())==1
        queries.append(dict(key=int(a),target=int(target),old=int(mp[a]),revised=bool(a==k),spikes=sp.tolist(),dend=dv.tolist(),pred=int(np.argmax(sp)) if unique else None,correct=int(unique and np.argmax(sp)==target),dend_correct=int(np.argmax(dv)==target)))
    return dict(mapping=list(mp),new=int(new),key=int(k),order=list(order),desired=desired,queries=queries,mode=mode,dep=depression,dt=dt,stochastic=stochastic,delay=delay,revisions=revisions,seed=seed,invalid=int(r['invalid']),finite=bool(np.isfinite(r['v']).all()),spikes=int(r['spike'].sum()),arrivals=int(r['arrivals']),seconds=r['seconds'],fast_mean=r['fast'][mask].reshape(3,4,3,4).mean(axis=(1,3)).tolist())

def summary(rows):
    revised=[q for r in rows for q in r['queries'] if q['revised']];other=[q for r in rows for q in r['queries'] if not q['revised']]
    return dict(episodes=len(rows),revised=sum(q['correct'] for q in revised),revised_n=len(revised),other=sum(q['correct'] for q in other),other_n=len(other),all_correct=sum(all(q['correct'] for q in r['queries']) for r in rows),revised_dend=sum(q['dend_correct'] for q in revised),other_dend=sum(q['dend_correct'] for q in other),invalid=sum(r['invalid'] for r in rows),finite=all(r['finite'] for r in rows))

def main():
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--seed',type=int,default=205);p.add_argument('--count',type=int,default=12);p.add_argument('--dep',type=float,default=.95);p.add_argument('--mode',default='overwrite');p.add_argument('--noise',action='store_true');p.add_argument('--dt',type=float,default=.1);p.add_argument('--delay',type=float,default=100.);p.add_argument('--revisions',type=int,default=1);a=p.parse_args();net,mask=build(a.seed);rows=[]
    path=ROOT/('pilot.json' if a.pilot else f'run_{a.seed}_{a.dep}_{a.mode}_{a.noise}_{a.dt}_{a.delay}_{a.revisions}.json')
    jobs=[(dep,c) for dep in (0.,.5,.85,.95,1.) for c in make_cases(100,3)] if a.pilot else [(a.dep,c) for c in make_cases(a.seed+100000,a.count)]
    for j,(dep,c) in enumerate(jobs):
        r=protocol(net,mask,*c,depression=dep,seed=1000+(j%3 if a.pilot else j),stochastic=a.noise,dt=a.dt,mode=a.mode,delay=a.delay,revisions=a.revisions);rows.append(r);path.write_text(json.dumps(dict(topology=a.seed,summary=summary(rows),rows=rows),indent=2));print(j,dep,[(q['key'],q['target'],q['spikes'],q['correct']) for q in r['queries']],round(r['seconds'],3),flush=True)
    print(summary(rows),flush=True)
if __name__=='__main__':main()
