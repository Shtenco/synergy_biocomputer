"""V15 pilot: five-compartment spiking reservoir; paired plastic/frozen topology.
Not a reproduction of the complete V1 chemistry. No BPTT in the reservoir.
"""
import argparse,json,math,random,time,collections,hashlib
from pathlib import Path
import numpy as np
from numba import njit

@njit(cache=True)
def rates():
    table=np.empty((4097,6),np.float32)
    for i in range(4097):
        v=-120+i*.05
        x=(v+40)/10; a=1. if abs(x)<1e-7 else x/(-math.expm1(-x)); b=4*math.exp(-(v+65)/18)
        c=.07*math.exp(-(v+65)/20); d=1/(1+math.exp(-(v+35)/10))
        x=(v+55)/10; e=.1 if abs(x)<1e-7 else .1*x/(-math.expm1(-x)); f=.125*math.exp(-(v+65)/80)
        for k,(p,q) in enumerate(((a,b),(c,d),(e,f))):
            table[i,k]=p/(p+q);table[i,k+3]=-math.expm1(-.125*(p+q))
    return table

@njit(cache=True)
def run(seqs,starts,pre,branch,delay,w,inputs,table,plastic,steps,groups):
    N,K=pre.shape;dt=.125; F=groups*3
    X=np.empty((len(seqs)-len(starts),F*3),np.float32);Y=np.empty(len(X),np.int32)
    v=np.full((N,5),-65,np.float32); gate=np.empty((N,3),np.float32)
    ampa=np.zeros((N,5),np.float32);nmda=ampa.copy();gaba=ampa.copy();ca=np.zeros(N,np.float32)
    hist=np.zeros((8,N),np.uint8);spikes=np.zeros(N,np.uint8);ever=spikes.copy();trace=np.zeros(N,np.float32);resource=np.ones(N,np.float32)
    slow=np.zeros(F,np.float32);prev=slow.copy();feat=slow.copy();seen=np.zeros(N,np.uint8)
    excit=K*3//4; t=0; r=0;start_index=0;invalid=0;total_spikes=0
    for j in range(len(seqs)-1):
        if start_index<len(starts) and j==starts[start_index]:
            start_index+=1;v[:]=-65;gate[:]=table[1100,:3];ampa[:]=0;nmda[:]=0;gaba[:]=0;ca[:]=0;hist[:]=0;trace[:]=0;resource[:]=1;slow[:]=0;prev[:]=0;t=0
        if start_index<len(starts) and j+1==starts[start_index]:continue
        tok=seqs[j];feat[:]=0
        for step in range(steps):
            for i in range(N):
                # Separate fast AMPA, slow voltage-dependent NMDA, fast GABA-A.
                for c in range(1,5):
                    ampa[i,c]*=.96;nmda[i,c]*=.997;gaba[i,c]*=.98
                for k in range(K):
                    p=pre[i,k];c=branch[i,k];s=hist[(t-delay[i,k])%8,p]
                    if s:
                        if k<excit:
                            ampa[i,c]+=w[i,k]*resource[p];nmda[i,c]+=.18*w[i,k]*resource[p]
                        else:gaba[i,c]+=w[i,k]
                    if plastic and k<excit and s:
                        # Depression on arrival, using the postsynaptic trace.
                        w[i,k]=max(.015,w[i,k]-.0018*trace[i]*w[i,k])
                old=v[i,0];js=max(0,min(4096,int((old+120)*20+.5)))
                for k in range(3):gate[i,k]+=table[js,k+3]*(table[js,k]-gate[i,k])
                m,h,n=gate[i];gna=120*m*m*m*h;gk=36*n*n*n*n
                basal=(v[i,1]+v[i,2])*.42; apical=v[i,3]*.24
                soma=(old+dt*(gna*50-gk*77-.3*54.387+basal+apical+2.5))/(1+dt*(gna+gk+.3+1.08))
                # Two basal branches, active apical trunk, and distal tuft.
                for c in range(1,5):
                    u=v[i,c];parent=old if c<4 else v[i,3]
                    child=v[i,4] if c==3 else u; coupling=.42 if c<3 else .24
                    gnm=nmda[i,c]/(1+.28*math.exp(max(-30.,min(30.,-.062*u))))
                    gca=.35/(1+math.exp(max(-30.,min(30.,-(u+35)/6)))) if c>=3 else 0.
                    stim=inputs[tok,i] if c==1 else (.35*inputs[tok,i] if c==4 else 0.)
                    gchild=.18 if c==3 else 0.
                    v[i,c]=(u+dt*(-.15*65+coupling*parent+gchild*child-78*gaba[i,c]+110*gca+stim))/(1+dt*(.15+coupling+gchild+ampa[i,c]+gnm+gaba[i,c]+gca))
                ca[i]=.995*ca[i]+.005*max(0.,(v[i,3]+50)/30)
                soma-=dt*.35*ca[i]*(soma+80)/(1+dt*.35*ca[i])
                v[i,0]=soma; fired=old<0 and soma>=0;spikes[i]=fired
                if fired:
                    ever[i]=1;total_spikes+=1
                    if plastic:
                        for k in range(excit):
                            p=pre[i,k];w[i,k]=min(.8,w[i,k]+.0015*trace[p]*(.8-w[i,k]))
                for c in range(5):
                    if not math.isfinite(v[i,c]) or v[i,c]<-130 or v[i,c]>125:invalid+=1
                g=i*groups//N;feat[g]+=fired
            # Delayed presynaptic spikes read from the preceding ring, not sequential updates.
            for i in range(N):
                trace[i]=.985*trace[i]+spikes[i];resource[i]=min(1.,resource[i]+.012)*(1-.22*spikes[i]);hist[t%8,i]=spikes[i]
            t+=1
        for i in range(N):
            g=i*groups//N;feat[groups+g]+=(v[i,0]+65)/30;feat[2*groups+g]+=(v[i,3]+65)/30
        feat/=N/groups
        X[r,:F]=feat;X[r,F:2*F]=prev;X[r,2*F:]=slow;Y[r]=seqs[j+1];r+=1
        prev[:]=feat;slow[:]=.94*slow+.06*feat
    return X[:r],Y[:r],int(ever.sum()),int(total_spikes),invalid

def encode(rows,ids):
    a=[];starts=[]
    for row in rows:
        starts.append(len(a));a.extend([ids['<bos>'],*[ids.get(c,ids['<unk>']) for c in row['text']],ids['<eos>']])
    return np.array(a,np.int32),np.array(starts,np.int32)

def scores(x,y,W,b):
    l=x@W.T+b;l-=l.max(axis=1,keepdims=True);loss=np.log(np.exp(l).sum(axis=1))-l[np.arange(len(y)),y]
    return {'n':len(y),'correct':int((l.argmax(axis=1)==y).sum()),'accuracy':float((l.argmax(axis=1)==y).mean()),'nats':float(loss.mean()),'perplexity':float(np.exp(loss.mean()))}

def fit(x,y,xv,yv,V,seed):
    mean=x.mean(0);scale=np.maximum(x.std(0),.035);x=(x-mean)/scale;xv=(xv-mean)/scale
    W=np.zeros((V,x.shape[1]),np.float32);b=np.zeros(V,np.float32);rng=np.random.default_rng(seed);best=1e9
    # Local supervised delta at readout contacts. This is a dense linear decoder,
    # deliberately identical between conditions; it is not claimed as brain intelligence.
    # Full-batch local output-contact gradient, stable Adam and L2 regularization.
    # Feature trajectories are frozen for both conditions; no gradient enters the reservoir.
    mw=np.zeros_like(W);vw=np.zeros_like(W);mb=np.zeros_like(b);vb=np.zeros_like(b)
    for ep in range(1,161):
        logits=x@W.T+b;logits-=logits.max(axis=1,keepdims=True)
        p=np.exp(logits);p/=p.sum(axis=1,keepdims=True);p[np.arange(len(y)),y]-=1
        gw=p.T@x/len(y)+.003*W;gb=p.mean(axis=0)
        mw=.9*mw+.1*gw;vw=.999*vw+.001*gw*gw;mb=.9*mb+.1*gb;vb=.999*vb+.001*gb*gb
        step=.01*math.sqrt(1-.999**ep)/(1-.9**ep)
        W-=step*mw/(np.sqrt(vw)+1e-8);b-=step*mb/(np.sqrt(vb)+1e-8)
        if ep%5==0:
            val=scores(xv,yv,W,b)
            if val['nats']<best:
                best=val['nats'];ww=W.copy();bb=b.copy()
    return ww/scale,bb-(ww/scale)@mean

def ngram(train,test,ids,order=5):
    counts=collections.defaultdict(collections.Counter);V=len(ids)
    for row in train:
        a=[ids['<bos>']]+[ids.get(c,ids['<unk>']) for c in row['text']]+[ids['<eos>']]
        for j in range(1,len(a)):
            for k in range(min(order-1,j)+1):counts[tuple(a[j-k:j])][a[j]]+=1
    correct=n=0;loss=0.
    for row in test:
        a=[ids['<bos>']]+[ids.get(c,ids['<unk>']) for c in row['text']]+[ids['<eos>']]
        for j in range(1,len(a)):
            p=np.full(V,1/V)
            for k in range(min(order-1,j)+1):
                c=counts.get(tuple(a[j-k:j]));
                if c:
                    total=sum(c.values());p*=5/(total+5)
                    for t,v in c.items():p[t]+=v/(total+5)
            correct+=int(p.argmax()==a[j]);loss-=math.log(p[a[j]]);n+=1
    return {'n':n,'correct':correct,'accuracy':correct/n,'nats':loss/n,'perplexity':math.exp(loss/n)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--corpus',type=Path,default=Path('corpus.json'));ap.add_argument('--output',type=Path,default=Path('results.json'));ap.add_argument('--cells',type=int,default=256);ap.add_argument('--steps',type=int,default=16);ap.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);args=ap.parse_args()
    raw=args.corpus.read_bytes();data=json.loads(raw);vocab=['<bos>','<eos>','<unk>']+sorted(set(''.join(r['text'] for r in data['train'])));ids={c:i for i,c in enumerate(vocab)};parts={k:encode(rows,ids) for k,rows in data.items()};N=args.cells;K=16;groups=16;assert N%groups==0 and N>=32
    table=rates();res={'config':{'cells':N,'compartments':5,'incoming_per_cell':K,'steps':args.steps,'dt_ms':.125,'vocabulary':len(vocab),'seeds':args.seeds},'corpus_sha256':hashlib.sha256(raw).hexdigest(),'documents':{k:len(v) for k,v in data.items()},'unknown_chars':{k:sum(c not in ids for r in rows for c in r['text']) for k,rows in data.items()},'ngram5':ngram(data['train'],data['test'],ids),'runs':[]}
    for seed in args.seeds:
        rng=np.random.default_rng(seed);pre=np.empty((N,K),np.int32);ex=np.flatnonzero(np.arange(N)%5!=0);inh=np.flatnonzero(np.arange(N)%5==0)
        for i in range(N):
            pre[i,:12]=rng.choice(ex[ex!=i],12,replace=False);pre[i,12:]=rng.choice(inh[inh!=i],4,replace=False)
        branch=rng.integers(1,5,(N,K),dtype=np.int32);delay=rng.integers(1,8,(N,K),dtype=np.int32);initial=rng.uniform(.1,.2,(N,K)).astype(np.float32);initial[:,12:]=.25
        inputs=np.zeros((len(vocab),N),np.float32)
        for i in range(len(vocab)):inputs[i,rng.choice(N,N//5,replace=False)]=75
        for plastic in [False,True]:
            start=time.monotonic();w=initial.copy()
            x,y,active,spikes,bad=run(*parts['train'],pre,branch,delay,w,inputs,table,plastic,args.steps,groups)
            # Re-record training trajectories after plasticity freezes (same decoder protocol).
            if plastic:
                x,y,_,_,bad4=run(*parts['train'],pre,branch,delay,w,inputs,table,False,args.steps,groups)
                bad+=bad4
            xv,yv,_,_,bad2=run(*parts['dev'],pre,branch,delay,w,inputs,table,False,args.steps,groups)
            xt,yt,_,_,bad3=run(*parts['test'],pre,branch,delay,w,inputs,table,False,args.steps,groups)
            W,b=fit(x,y,xv,yv,len(vocab),seed);result={'seed':seed,'plastic':plastic,'train_targets':len(y),'active_cells':active,'spikes':spikes,'changed_contacts':int((w!=initial).sum()),'max_abs_delta':float(np.max(abs(w-initial))),'invalid_voltage_steps':bad+bad2+bad3,'test':scores(xt,yt,W,b),'validation':scores(xv,yv,W,b),'wall_s':time.monotonic()-start};res['runs'].append(result);print(json.dumps(result),flush=True);args.output.write_text(json.dumps(res,indent=2)+'\n')
            assert bad+bad2+bad3==0
    print(json.dumps(res,indent=2))
if __name__=='__main__':main()
