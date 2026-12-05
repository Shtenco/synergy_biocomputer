"""Word prediction directly from original HH trajectories. External local readout, no BPTT."""
import math,json,time
from pathlib import Path
import numpy as np
from language import prepare,baseline
from bio100_v2 import build,simulate


def main():
    rng=np.random.default_rng(42);vocab,data=prepare('word');nv=len(vocab);net=build(100);initial=net['edges'][:,3].copy();code=np.array([36+rng.choice(20,5,replace=False) for _ in vocab]);duration=35;results={};start=time.perf_counter();rows=[]
    for part,split in enumerate(data):
        features=[];spikes=invalid=0
        for x,y in split:
            inj=np.zeros((100,len(x),4))
            for t,token in enumerate(x):inj[code[token],t,:]=[0,t*duration+2,(t+1)*duration-4,550]
            r=simulate(net,dt=.1,duration=duration*len(x),background=0,stim=False,learning=part==0,stochastic=False,inj=inj)
            if part==0:net['edges'][:,3]=np.clip(r['weights'],.25*initial,4*initial)
            # Dendritic mean voltage and AIS spikes; fixed extraction, no class information.
            for t,target in enumerate(y):
                lo=t*duration;hi=(t+1)*duration
                dend=np.clip((r['v'][lo+8:hi, :, 1:4].mean(axis=(0,2))+72)/40,0,1)
                sp=np.clip(r['spike'][lo*10:hi*10,:].sum(axis=0)/5,0,1)
                features.append((np.r_[dend,sp],int(target)))
            spikes+=int(r['spike'].sum());invalid+=int(r['invalid'])
        rows.append(features);results[str(part)]=dict(tokens=len(features),spikes=spikes,invalid=invalid);print('HH split',part,results[str(part)],time.perf_counter()-start,flush=True)
    # 100 cells, two physiological traces each; local readout contacts, signed effective conductance.
    w=np.zeros((nv,200));bias=np.zeros(nv)
    def evaluate(part,train=False):
        c=0;l=0
        for f,y in part:
            # Explicit per-output synaptic reductions, not dense matmul.
            a=np.array([bias[j]+np.sum(w[j]*f) for j in range(nv)]);p=np.exp(a-a.max());p/=p.sum();c+=int(np.argmax(p)==y);l-=math.log(max(1e-12,p[y]))
            if train:
                for j in range(nv):
                    e=.12*((1 if j==y else 0)-p[j]);w[j]=np.clip(w[j]+e*f,-4,4);bias[j]+=.25*e
        return dict(accuracy=c/len(part),perplexity=math.exp(l/len(part)),targets=len(part))
    before=evaluate(rows[2]);curve=[]
    for epoch in range(6):curve.append(dict(train=evaluate([rows[0][i] for i in rng.permutation(len(rows[0]))],True),validation=evaluate(rows[1])))
    after=evaluate(rows[2]);result=dict(neurons=100,compartments=500,contacts=len(initial),duration_per_token_ms=duration,before=before,after=after,curve=curve,splits=results,changed_recurrent_contacts=int(np.count_nonzero(net['edges'][:,3]!=initial)),baselines={str(k):baseline(data[0],data[2],nv,k) for k in (1,2,3,4)},seconds=time.perf_counter()-start)
    Path('hh_language_results.json').write_text(json.dumps(result,indent=2));np.savez_compressed('hh_language_model.npz',**net,readout=w,bias=bias,code=code,vocab=np.array(vocab));print('HH result',after,flush=True)
if __name__=='__main__':main()
