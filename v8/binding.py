"""Physical online key/value binding. No learned lookup or external class decoder.
Fixed sensor and output group encoding is an experimental interface, not an emergent representation.
"""
from pathlib import Path
import os,sys,json,time,itertools,argparse
import numpy as np
ROOT=Path(__file__).resolve().parent
V3=Path(os.environ.get('BIO_V3',ROOT.parent/'APEX_BIO_V3'))
if not V3.exists():V3=ROOT.parent/'v3'
sys.path.insert(0,str(V3))
import bio_scaled_core as base
import bio_fast_core as fast
KEY=np.arange(36,48).reshape(3,4)
VAL=np.arange(56,68).reshape(3,4)
DIS=np.arange(48,56).reshape(2,4)

def build(seed,base_g=.15):
    net=base.build(seed)
    new=[]
    for i in KEY.ravel():
        for j in VAL.ravel():new.append((i,j,1+int(i%2),base_g,.45,160.,40.,1.5))
    old=len(net['edges']);net['edges']=np.concatenate([net['edges'],np.array(new)])
    return net,np.arange(len(net['edges']))>=old

def episode(net,mask,mapping,order,query,distractors,*,gain=16.,tau=3000.,maxg=25.,delay=90.,dt=.1,erase=False,stochastic=False,seed=1234,write=True,key_cells=KEY,val_cells=VAL,dis_cells=DIS,out_cells=None,tonic=220.):
    # Observe key and value pairs; later inject ONLY the query key and a uniform output drive.
    n=len(net['ty']);inj=np.zeros((n,8,4));windows=[]
    for k,key in enumerate(order):
        t=5+65*k
        inj[key_cells[key],k,:]=[0,t,t+28,780.]
        inj[val_cells[mapping[key]],k,:]=[0,t+12,t+40,1000.]
        windows.append([t,t+45])
    last=175
    for k,d in enumerate(distractors):
        t=last+8+k*12
        if t+10<last+delay-5:inj[dis_cells[d],k+3,:]=[0,t,t+10,650.]
    q=last+delay;inj[key_cells[query],7,:]=[0,q,q+35,780.]
    inj[val_cells.ravel(),7,:]=[0,q,q+65,tonic]
    if out_cells is None:out_cells=val_cells
    r=fast.simulate(net,dt=dt,duration=q+65,background=0,stim=False,learning=False,stochastic=stochastic,noise_seed=seed,seed=seed,inj=inj,fastmask=mask,write_windows=np.array(windows) if write else np.zeros((0,2)),fast_gain=gain,fast_tau=tau,fast_max=maxg,erase_at=q-2 if erase else -1)
    i0=int(np.ceil((q+8)/dt));i1=int(round((q+65)/dt));sp=r['spike'][i0:i1,out_cells.ravel()].sum(axis=0).reshape(3,4).sum(axis=1)
    dv=r['v'][int(q+8):,out_cells.ravel(),1:3].mean(axis=(0,2)).reshape(3,4).mean(axis=1)
    som=r['v'][int(q+8):,out_cells.ravel(),0].mean(axis=0).reshape(3,4).mean(axis=1)
    pred=int(np.argmax(dv));spred=int(np.argmax(sp+.01*(som+70))); pure=int(sp[mapping[query]]==sp.max() and np.sum(sp==sp.max())==1)
    fw=r['fast'][mask].reshape(3,4,3,4).mean(axis=(1,3))
    return dict(correct=int(pred==mapping[query]),spike_correct=int(spred==mapping[query]),pure_spike_correct=pure,pred=pred,spred=spred,target=int(mapping[query]),spikes=sp.tolist(),dend=dv.tolist(),soma=som.tolist(),fast=fw.tolist(),invalid=int(r['invalid']),finite=bool(np.isfinite(r['v']).all()),spike_total=int(r['spike'].sum()),arrivals=int(r['arrivals']),changed=int(np.count_nonzero(r['fast']>1e-9)),q_ms=q,seconds=r['seconds'])

def cases(seed,count,duplicates=False):
    rng=np.random.default_rng(seed);rows=[]
    maps=list(itertools.permutations(range(3))) if not duplicates else [m for m in itertools.product(range(3),repeat=3) if len(set(m))<3]
    # Equally many episodes per queried key/target; all input sequences unique.
    assert count%9==0
    for q in range(3):
        for target in range(3):
            pool=[(mp,order,q,ds) for mp in maps if mp[q]==target for order in itertools.permutations(range(3)) for ds in itertools.product(range(2),repeat=4)]
            for i in rng.permutation(len(pool))[:count//9]:rows.append(pool[i])
    rng.shuffle(rows);assert len(set(rows))==count
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--seed',type=int,default=101);p.add_argument('--count',type=int,default=36);p.add_argument('--delay',type=float,default=90.);p.add_argument('--gain',type=float,default=16.);p.add_argument('--maxg',type=float,default=25.);p.add_argument('--mode',choices=['full','fixed','erase','short','noise','fine','duplicates','duplicate_fixed'],default='full');a=p.parse_args()
    net,mask=build(a.seed);rows=[];t=time.perf_counter();out=ROOT/(f'pilot_{a.seed}.json' if a.pilot else f'binding_{a.seed}_{a.mode}_{a.delay:g}.json')
    if a.pilot:
        for gain in (8.,16.,24.):
            for maxg in (12.,25.,40.):
                row=episode(net,mask,(1,2,0),(0,1,2),1,(0,1,1,0),gain=gain,maxg=maxg,delay=a.delay);row.update(gain=gain,maxg=maxg);rows.append(row);print(gain,maxg,row,flush=True)
    else:
        for mp,order,q,ds in cases(a.seed+123456,a.count,duplicates=a.mode in ('duplicates','duplicate_fixed')):
            row=episode(net,mask,mp,order,q,ds,gain=0. if a.mode in ('fixed','duplicate_fixed') else a.gain,maxg=a.maxg,delay=a.delay,erase=a.mode=='erase',tau=35. if a.mode=='short' else 3000.,stochastic=a.mode=='noise',dt=.05 if a.mode=='fine' else .1,seed=1234+len(rows));row.update(mapping=list(mp),order=list(order),query=q,distractors=list(ds));rows.append(row)
            if len(rows)%12==0:print(a.seed,a.mode,a.delay,len(rows),sum(r['correct'] for r in rows)/len(rows),sum(r['spike_correct'] for r in rows)/len(rows),time.perf_counter()-t,flush=True)
    res=dict(seed=a.seed,mode=a.mode,delay=a.delay,contacts=len(net['edges']),plastic_contacts=int(mask.sum()),count=len(rows),accuracy=sum(r['correct'] for r in rows)/len(rows),spike_accuracy=sum(r['spike_correct'] for r in rows)/len(rows),pure_spike_accuracy=sum(r.get('pure_spike_correct',0) for r in rows)/len(rows),invalid=sum(r['invalid'] for r in rows),elapsed=time.perf_counter()-t,rows=rows)
    out.write_text(json.dumps(res,indent=2));print({k:v for k,v in res.items() if k!='rows'},flush=True)
if __name__=='__main__':main()
