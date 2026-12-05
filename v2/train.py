"""BIO-100 v2: real conductance-based trials, local supervised synaptic learning.
No dense neural layers or gradients. Dataset split, fixed seeds, controls.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from bio100_v2 import simulate

I=np.arange(36,52); O=np.arange(56,62); CLASSES=3
BASE=2.7; DURATION=70.; DT=.1
NIN=len(I); NOUT=len(O)

def data(seed):
    X,y=load_digits(return_X_y=True)
    X=X.reshape(-1,4,2,4,2).mean(axis=(2,4)).reshape(-1,16)/16
    rng=np.random.default_rng(seed)
    tr=[];va=[];te=[]
    for c in range(CLASSES):
        ids=rng.permutation(np.flatnonzero((y==c)&(np.arange(len(y))>=6)))
        tr.extend(ids[:90]);va.extend(ids[90:110]);te.extend(ids[110:150])
    return X,y,rng.permutation(tr),rng.permutation(va),rng.permutation(te)

def make_net():
    net=dict(np.load(Path(__file__).with_name('network100.npz')))
    first=len(net['edges']); new=[]
    for j in O:
        for i in I:
            new.append((i,j,1+(i%2),BASE,.5,180.,50.,1.5))
    net['edges']=np.vstack((net['edges'],new))
    return net,first

def trial(net,x,seed=100,stochastic=False,dt=DT):
    inj=np.zeros((100,1,4));inj[I,0,:]=np.array([np.zeros(NIN),np.full(NIN,5.),np.full(NIN,55.),60+520*x]).T
    inj[O,0,:]=[0,5,70,35]
    return simulate(net,dt=dt,duration=DURATION,background=0,stim=False,learning=False,stochastic=stochastic,inj=inj,seed=seed)

def outputs(r):
    # Two independent physiological readout modalities. First = dendritic mean,
    # second = spike rate plus small continuous voltage term for equal spike counts.
    vv=r['v'][12:65,O,1:3].mean(axis=(0,2)).astype(float)
    ss=r['spcount'][O].astype(float)+.015*(r['v'][12:65,O,0].mean(axis=0)+65)
    return np.stack((vv,ss))

class LocalMemory:
    def __init__(self):
        # Flat vectors indexed by physical contacts, not learned matrix layers.
        n=NIN*NOUT;self.pos=np.zeros(n);self.neg=np.zeros(n)
        self.npos=np.zeros(NOUT);self.nneg=np.zeros(NOUT)
        self.early=np.full(n,BASE);self.late=np.full(n,BASE)
    def target(self,beta):
        w=np.empty_like(self.pos)
        for k in range(NOUT):
            sl=slice(k*NIN,(k+1)*NIN)
            d=self.pos[sl]-self.neg[sl]
            raw=np.exp(np.clip(beta*d,-5,5))
            w[sl]=np.clip(BASE*raw/raw.mean(),.10,18.)
        return w
    def update(self,tag,label,beta):
        for k in range(NOUT):
            sl=slice(k*NIN,(k+1)*NIN)
            # Local heterosynaptic competition: inputs to this cell only.
            e=tag[sl]/max(.05,tag[sl].mean())
            if k//2==label:
                self.npos[k]+=1;self.pos[sl]+=(e-self.pos[sl])/self.npos[k]
            else:
                self.nneg[k]+=1;self.neg[sl]+=(e-self.neg[sl])/self.nneg[k]
        self.early=self.target(beta)
        self.late+=.12*(self.early-self.late)
        return .25*self.early+.75*self.late

def fit(net,first,X,y,ids,beta,shuffle=False,calcium=True,seed=0):
    mem=LocalMemory(); labels=y[ids].copy()
    if shuffle:labels=np.random.default_rng(seed+999).permutation(labels)
    net['edges'][first:,3]=BASE
    invalid=0;active=0;max_spine=.05
    for n,idx in enumerate(ids):
        r=trial(net,X[idx]);invalid+=r['invalid'];active+=r['spcount'][I].sum()>0
        max_spine=max(max_spine,float(r['spine_ca'].max()))
        tag=r['tag' if calcium else 'release_trace'][first:]
        net['edges'][first:,3]=mem.update(tag,labels[n],beta)
    return mem,dict(invalid=int(invalid),sensory_active=int(active),max_spine_uM=max_spine)

def infer(net,X,ids,stochastic=False,dt=DT):
    val=[];invalid=0;spikes=0
    for idx in ids:
        r=trial(net,X[idx],seed=int(idx)+100,stochastic=stochastic,dt=dt)
        val.append(outputs(r));invalid+=r['invalid'];spikes+=r['spcount'][O].sum()
    return np.asarray(val),int(invalid),int(spikes)

def score(val,y,mean,sd):
    z=(val-mean)/sd
    s=z.reshape(-1,2,CLASSES,2).mean(axis=3)
    pred=s.argmax(axis=2);a=(pred==y[:,None]).mean(axis=0)
    return a,pred

def calibrate(net,X,ids):
    v,_,_=infer(net,X,ids)
    return v.mean(axis=0),np.maximum(v.std(axis=0),np.array([[.2],[.1]]))

def metrics(v,y,mean,sd):
    a,p=score(v,y,mean,sd)
    confusion=[]
    for m in range(2):
        c=np.zeros((CLASSES,CLASSES),int)
        for t,q in zip(y,p[:,m]):c[t,q]+=1
        confusion.append(c.tolist())
    return dict(accuracy_dendrite=float(a[0]),accuracy_spike=float(a[1]),confusion_dendrite=confusion[0],confusion_spike=confusion[1],pred_dendrite=p[:,0].tolist(),pred_spike=p[:,1].tolist())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=42);ap.add_argument('--out',default='results');a=ap.parse_args()
    t=time.time();out=Path(a.out);out.mkdir(exist_ok=True);X,y,tr,va,te=data(a.seed)
    net,first=make_net();res={'seed':a.seed,'train_indices':tr.tolist(),'validation_indices':va.tolist(),'test_indices':te.tolist(),'test_labels':y[te].tolist(),'base_conductance_nS':BASE,'contacts':len(net['edges']),'new_trainable_contacts':len(net['edges'])-first,'calibration_indices':tr[:60].tolist(),'conditions':{},'validation':[]}
    # Training only. Select gain on disjoint validation, never on test.
    mem,info=fit(net,first,X,y,tr,2.0);print('fit',info,'elapsed',time.time()-t,flush=True)
    # Freeze class-memory statistics. Tune only conductance expression on validation.
    for beta in [0.75,1.5,2.5,4.0,6.0]:
        net['edges'][first:,3]=mem.target(beta)
        mean,sd=calibrate(net,X,tr[:60]);v,iv,sp=infer(net,X,va)
        acc,_=score(v,y[va],mean,sd);rec=dict(beta=beta,accuracy_dendrite=float(acc[0]),accuracy_spike=float(acc[1]),invalid=iv)
        res['validation'].append(rec);print('val',rec,'elapsed',time.time()-t,flush=True)
    beta=max(res['validation'],key=lambda r:(r['accuracy_dendrite'],r['accuracy_spike']))['beta'];res['selected_beta']=beta
    # Primary metric fixed as dendrite before evaluating test. Also report spike readout.
    for name in ['untrained','trained','shuffled','no_spine_calcium']:
        if name=='untrained':net['edges'][first:,3]=BASE;fitinfo={}
        elif name=='trained':net['edges'][first:,3]=mem.target(beta);fitinfo=info
        else:
            m,fitinfo=fit(net,first,X,y,tr,beta,shuffle=name=='shuffled',calcium=name!='no_spine_calcium',seed=a.seed)
            net['edges'][first:,3]=m.target(beta)
        mean,sd=calibrate(net,X,tr[:60]);v,iv,sp=infer(net,X,te)
        z=metrics(v,y[te],mean,sd);z.update(fitinfo=fitinfo,invalid=iv,output_spikes=sp,weight_range=[float(net['edges'][first:,3].min()),float(net['edges'][first:,3].max())]);res['conditions'][name]=z
        if name=='trained':
            np.savez_compressed(out/f'model_seed{a.seed}.npz',**net,readout_mean=mean,readout_sd=sd,positive_memory=mem.pos,negative_memory=mem.neg,early=mem.early,late=mem.late,train_indices=tr,validation_indices=va,test_indices=te)
        print('test',name,z['accuracy_dendrite'],z['accuracy_spike'],z['weight_range'],'elapsed',time.time()-t,flush=True)
        (out/f'seed{a.seed}.json').write_text(json.dumps(res,indent=2))
    res['wall_seconds']=time.time()-t;(out/f'seed{a.seed}.json').write_text(json.dumps(res,indent=2))

if __name__=='__main__':main()
