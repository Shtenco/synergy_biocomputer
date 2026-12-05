import argparse,json,time
from pathlib import Path
import numpy as np
from assembly import Network,encode,features,readout
from v3_language import prepare,baseline

def temporal(kind,seed):
    from itertools import product
    r=np.random.default_rng(seed); examples=[]
    for a,b in product(range(2),repeat=2):
        distractors=(4,5,7,8) if kind=='switch' else (2,3,4,5)
        for distract in product(distractors,repeat=5):
            if kind=='xor':x=[a,*distract,b,6];label=a^b
            elif kind=='copy':x=[a,*distract,b,6];label=a
            else:x=[a,2+b,*distract,6];label=a if b else 0
            y=np.full(len(x),-1,np.int64);y[-1]=label;examples.append((np.array(x,np.int64),y))
    order=r.permutation(len(examples));parts=[[examples[i] for i in ids] for ids in (order[:600],order[600:750],order[750:1050])]
    assert len({tuple(x) for part in parts for x,y in part})==1050
    return [str(x) for x in range(9)],parts,2

def test(mode,modules,seed,control='full',epochs=12):
    start=time.perf_counter();r=np.random.default_rng(seed)
    if mode in ('xor','copy','switch'):vocab,data,no=temporal(mode,seed)
    else:vocab,data=prepare(mode);no=4 if mode=='sentence' else len(vocab)
    net=Network(modules,len(vocab),seed)
    if control=='local':
        for i in range(net.n):net.pre[i,12:]=i//80*80+(net.pre[i,12:]%80)
    oldw=net.w.copy();oldu=net.u.copy();recur=control!='no_recurrence';reset=control=='reset'
    if control!='fixed':
        for _ in range(3):
            for i in r.permutation(len(data[0])):
                encode(data[0][i][0],net.code,net.pre,net.w,net.u,net.usage,net.decay,True,recur,reset)
    train,val,te=[features(net,part,recur,reset) for part in data]
    w=np.zeros((no,net.n*2),np.float32);bias=np.zeros(no)
    def ev(z):return readout(*z,w,bias,np.arange(len(z[1])),False,0.)
    before=ev(te);best=-1.;best_ep=0;curve=[]
    for epoch in range(epochs):
        tr=readout(*train,w,bias,r.permutation(len(train[1])),True,.7);v=ev(val);curve.append([list(tr),list(v)])
        if v[0]>best:best=v[0];best_ep=epoch+1;bestw=w.copy();bestb=bias.copy()
    w[:]=bestw;bias[:]=bestb;after=ev(te)
    row=dict(mode=mode,neurons=modules*100,seed=seed,control=control,train_examples=len(data[0]),test_examples=len(data[2]),before=before,after=after,validation_accuracy=best,best_epoch=best_ep,changed_sensory=int(np.count_nonzero(net.w!=oldw)),changed_recurrent=int(np.count_nonzero(net.u!=oldu)),active_assemblies=int(np.count_nonzero(train[0][:,:net.n].max(axis=0))),finite=bool(np.isfinite(w).all() and np.isfinite(train[0]).all()),baselines={str(k):baseline(data[0],data[2],no,k) for k in (1,2,3,4,6,9)},seconds=time.perf_counter()-start,curve=curve)
    if mode in ('char','syllable','word') and control=='full':
        prefix=[vocab.index('<bos>')]
        for t in range(64 if mode=='char' else 24):
            f=encode(np.array(prefix),net.code,net.pre,net.w,net.u,net.usage,net.decay,False,recur,reset)[-1]
            active=np.flatnonzero(f);a=np.array([bias[j]+np.sum(w[j,active]*f[active],dtype=np.float64) for j in range(no)])
            token=int(a.argmax());prefix.append(token)
            if vocab[token]=='<eos>':break
        row['greedy_generation']=('' if mode=='char' else ' ').join(vocab[i] for i in prefix[1:])
    np.savez_compressed(f'{mode}_{modules*100}_{seed}_{control}.npz',code=net.code,pre=net.pre,w=net.w,u=net.u,usage=net.usage,decay=net.decay,readout=w,bias=bias,vocab=np.array(vocab))
    return row

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite',choices=['temporal','language','scale'],default='temporal');a=p.parse_args();rows=[]
    if a.suite=='temporal':jobs=[(m,1,s,c) for m in ('xor','copy','switch') for s in (42,43,44) for c in ('full','fixed','reset','no_recurrence')]
    elif a.suite=='language':jobs=[(m,1,42,c) for m in ('char','syllable','word','sentence') for c in ('full','fixed','reset')]
    else:jobs=[(m,n,42,c) for n in (10,100) for m in ('xor','word','sentence') for c in ('full','local')]
    for job in jobs:
        row=test(*job);rows.append(row);print(job,row['after'],row['changed_recurrent'],round(row['seconds'],3),flush=True);Path(f'{a.suite}.json').write_text(json.dumps(rows,indent=2))
