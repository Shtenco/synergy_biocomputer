"""Contrastive numerical reference, fitted solely on V72 measured training features.
Pairwise margin updates promote teacher label and suppress strongest competitor.
No native STDP claim. Test split unchanged; grammar features are offline reference.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
from distributed72 import code, SEED

def fit(X,y,n,epochs=80):
    W=np.zeros((X.shape[1],n),np.float32);rng=np.random.default_rng(7301991)
    updates=0
    for _ in range(epochs):
        for i in rng.permutation(len(y)):
            z=X[i];s=z@W;t=y[i];s[t]=-np.inf;j=int(s.argmax())
            if z@W[:,t]-s[j]<1.:
                W[:,t]+=.1*z;W[:,j]-=.1*z;updates+=1
    return W,updates

def morph(w):
    q=w.lower();v=['word:'+w,'len:'+str(min(len(q)//2,6)), 'case:'+str(w[:1].isupper())]
    v+=['suffix'+str(k)+':'+q[-k:] for k in (1,2,3) if len(q)>=k]
    v+=['prefix'+str(k)+':'+q[:k] for k in (1,2) if len(q)>=k]
    return v

def main(a):
    a.out.mkdir(parents=True,exist_ok=False);plan=json.loads((a.src/'plan.json').read_text());hist=json.loads((a.src/'train.json').read_text())['rows'];assert [z['pair']+[z['target']] for z in hist]==plan['train'];labels=plan['labels'];ix={w:i for i,w in enumerate(labels)}
    X=np.array([[int(j in z['feature_hits']) for j in range(100)] for z in hist],np.float32); y=np.array([ix[z['target']] for z in hist]);T=np.array([[int(j//10 in code(v,'prev',10,3) and j%10 in code(w,'cur',10,3)) for j in range(100)] for v,w,t in plan['test']],np.float32);yt=np.array([ix[z[2]] for z in plan['test']]);
    U=X.sum(0);C=X.T@np.eye(len(labels))[y];prior=np.bincount(y,minlength=len(labels)); W0=C/np.maximum(prior,1)-(U[:,None]-C)/np.maximum(len(y)-prior,1);W,updates=fit(X,y,len(labels));
    # Features shared across word identities and role; not a grammar parser.
    def fs(v,w):return ['prev:'+f for f in morph(v)]+['cur:'+f for f in morph(w)]
    vocab=sorted({f for v,w,t in plan['train'] for f in fs(v,w)});fid={s:i for i,s in enumerate(vocab)}
    def vec(v,w):
        z=np.zeros(len(vocab),np.float32)
        for f in fs(v,w):
            if f in fid:z[fid[f]]=1
        return z/max(1,np.linalg.norm(z))*3
    Xm=np.array([vec(v,w) for v,w,t in plan['train']]);Tm=np.array([vec(v,w) for v,w,t in plan['test']]);WM,mu=fit(Xm,y,len(labels));WJ,ju=fit(np.c_[X,Xm],y,len(labels));
    def score(z,yy):
        order=np.argsort(-z,axis=1,kind='stable');return dict(n=len(yy),top1=int((order[:,0]==yy).sum()),top5=int((order[:,:5]==yy[:,None]).any(1).sum()),ties=int((z.max(1)[:,None]==z).sum(1).__gt__(1).sum()))
    out={n:{'trained':score(tr,y),'held_out':score(te,yt)} for n,tr,te in [('V72_contrast',X@W0,T@W0),('margin',X@W,T@W),('morphology',Xm@WM,Tm@WM),('joint',np.c_[X,Xm]@WJ,np.c_[T,Tm]@WJ)]};print(json.dumps(out,indent=2));np.savez_compressed(a.out/'weights.npz',W=W,baseline=W0,labels=labels);(a.out/'results.json').write_text(json.dumps(dict(scope=__doc__,scores=out,updates=updates,morph_updates=mu,joint_updates=ju,features=len(vocab),epochs=80),indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--src',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
