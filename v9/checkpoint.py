"""Conductance-only checkpoint; other physical state deliberately resets between episodes."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from overwrite import core,build,KEY,VAL,make_cases,ROOT

def topology_hash(net,mask):
    h=hashlib.sha256()
    for key in sorted(net):
        a=np.ascontiguousarray(net[key]);h.update(key.encode());h.update(a.dtype.str.encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    h.update(np.asarray(mask,dtype=np.bool_).tobytes());return h.hexdigest()

def save(path,net,mask,state):
    np.savez_compressed(path,fast=state,topology=topology_hash(net,mask))

def load(path,net,mask):
    with np.load(path,allow_pickle=False) as d:
        if str(d['topology'])!=topology_hash(net,mask):raise ValueError('topology mismatch')
        return d['fast'].copy()

def step(net,mask,state,key,value=None,dep=.95,seed=123):
    inj=np.zeros((len(net['ty']),2,4));write=value is not None
    inj[KEY[key],0]=[0,5,33 if write else 40,780.]
    if write:inj[VAL[value],0]=[0,17,45,1000.]
    else:inj[VAL.ravel(),1]=[0,5,70,220.]
    r=core.simulate(net,dt=.1,duration=70.,background=0,stim=False,learning=False,stochastic=False,noise_seed=seed,seed=seed,inj=inj,fastmask=mask,write_windows=np.array([[5.,50.]]) if write else np.empty((0,2)),fast_initial=state,fast_gain=16.,fast_tau=3000.,fast_max=25.,depression=dep)
    sp=r['spike'][130:700,VAL.ravel()].sum(axis=0).reshape(3,4).sum(axis=1)
    pred=int(np.argmax(sp)) if np.count_nonzero(sp==sp.max())==1 else None
    return r['fast'],dict(pred=pred,spikes=sp.tolist(),invalid=int(r['invalid']),finite=bool(np.isfinite(r['v']).all()))

def main():
    rows=[];out=ROOT/'checkpoints';out.mkdir(exist_ok=True);hashes=[]
    for seed in (205,206,207):
        net,mask=build(seed)
        for i,(mp,k,new,order) in enumerate(make_cases(seed+200000,6)):
            state=np.zeros(len(mask));invalid=0;finite=True
            for a in order:
                state,r=step(net,mask,state,a,mp[a]);invalid+=r['invalid'];finite &= r['finite']
            path=out/f'top{seed}_ep{i}.npz';save(path,net,mask,state);restored=load(path,net,mask);assert np.array_equal(state,restored)
            before=[];same=True
            for a in range(3):
                s,r=step(net,mask,state,a);ss,rr=step(net,mask,restored,a);same &= (r==rr and np.array_equal(s,ss));before.append(r['pred']==mp[a]);invalid+=r['invalid']+rr['invalid'];finite &= r['finite'] and rr['finite']
            state,r=step(net,mask,restored,k,new);invalid+=r['invalid'];finite &= r['finite'];desired=list(mp);desired[k]=new
            save(path.with_name(path.stem+'_updated.npz'),net,mask,state)
            after=[];raw=[]
            for a in range(3):
                _,r=step(net,mask,state,a);after.append(r['pred']==desired[a]);raw.append(r);invalid+=r['invalid'];finite &= r['finite']
            rows.append(dict(topology=seed,mapping=list(mp),changed_key=k,new=new,order=list(order),before=before,after=after,updated_correct=after[k],other_correct=sum(after[a] for a in range(3) if a!=k),roundtrip_equal=bool(same),raw=raw,invalid=invalid,finite=bool(finite)))
            (ROOT/'checkpoint_results.json').write_text(json.dumps(rows,indent=2));print(seed,i,before,after,same,flush=True)
        # Wrong topology must be rejected, even if two networks have the same edge count.
        wrong={k:v.copy() for k,v in net.items()};wrong['edges'][0,3]+=.01
        try:load(path,wrong,mask);raise AssertionError('accepted wrong topology')
        except ValueError:pass
    print('TOTAL',len(rows),sum(sum(r['before']) for r in rows),sum(r['updated_correct'] for r in rows),sum(r['other_correct'] for r in rows),sum(r['roundtrip_equal'] for r in rows),sum(r['invalid'] for r in rows))
if __name__=='__main__':main()
