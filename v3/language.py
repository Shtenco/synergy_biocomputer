"""Reduced event-driven cortical language experiment (not the detailed HH core).
All learned connections are explicit contacts. No dense matmul or BPTT.
Synthetic Russian narratives; fixed split by whole narrative. Prediction target is next observed token.
"""
import argparse, json, math, re, time
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from numba import njit


def corpus(seed=42):
    groups=[(['кот','пёс'],['увидел','нашёл','заметил'],['мяч','лист','камень','след'],'потом он подошёл.'),(['девочка','мама'],['прочитала','открыла','взяла'],['книгу','тетрадь','газету','записку'],'потом она улыбнулась.'),(['птица','белка'],['нашла','заметила','увидела'],['ветку','шишку','ягоду','траву'],'потом она спряталась.'),(['мальчик','ученик'],['нарисовал','сделал','увидел'],['дом','круг','корабль','рисунок'],'потом он рассказал.')]
    rng=np.random.default_rng(seed);split=[[],[],[]]
    for label,(subjects,verbs,objects,continuation) in enumerate(groups):
        rows=[(f'{t} {s} {v} {o}.',continuation,label) for t in ('утром','днём','вечером') for s in subjects for v in verbs for o in objects]
        order=rng.permutation(len(rows))[:40]
        for part,ids in enumerate((order[:24],order[24:32],order[32:40])):split[part].extend(rows[i] for i in ids)
    for part in split:rng.shuffle(part)
    assert len(set(r[0] for part in split for r in part))==sum(map(len,split))
    return split


def tokens(text,mode):
    if mode=='char':return list(text)
    words=re.findall(r'[а-яё]+|[.!?]',text)
    if mode!='syllable':return words
    out=[]
    for word in words:
        start=0
        for i,c in enumerate(word):
            if c in 'аеёиоуыэюя' and any(v in 'аеёиоуыэюя' for v in word[i+1:]):
                out.append(word[start:i+1]);start=i+1
        out.append(word[start:]+'|')
    return out


def prepare(mode):
    parts=corpus();raw=[]
    for part in parts:
        rows=[]
        for a,b,label in part:
            s=['<bos>']+tokens(a if mode=='sentence' else a+' '+b,'word' if mode=='sentence' else mode)
            if mode=='sentence':rows.append((s,label))
            else:rows.append((s+['<eos>'],None))
        raw.append(rows)
    vocab=sorted({x for row,_ in raw[0] for x in row});vocab.append('<unk>');ids={x:i for i,x in enumerate(vocab)}
    data=[]
    for part in raw:
        out=[]
        for row,label in part:
            x=np.array([ids.get(x,ids['<unk>']) for x in row],np.int64)
            if label is None:out.append((x[:-1],x[1:]))
            else:
                y=np.full(len(x),-1,np.int64);y[-1]=label;out.append((x,y))
        data.append(out)
    return vocab,data


def topology(n,nv,no,seed):
    rng=np.random.default_rng(seed);m=n//100;fan=12;dst=np.empty((n,fan),np.int64);w=np.empty((n,fan));exc=np.arange(n)%100<80
    for i in range(n):
        col=i//100;local=rng.choice(100,fan,replace=False)+100*col;dst[i]=local
        if m>1:
            parent=(col//10)*10 if col%10 else 0
            neighbor=(col+1)%m
            if parent==col:parent=neighbor
            dst[i,-2:]=[parent*100+int(rng.integers(80)),neighbor*100+int(rng.integers(80))]
        w[i]=rng.uniform(.12,.26,fan) if exc[i] else rng.uniform(.17,.30,fan)
    src=np.repeat(np.arange(n),fan);flatdst=dst.ravel();inc=np.argsort(flatdst,kind='stable');ptr=np.r_[0,np.cumsum(np.bincount(flatdst,minlength=n))].astype(np.int64)
    code=np.empty((nv,m,5),np.int64)
    for t in range(nv):
        for j in range(m):code[t,j]=j*100+36+rng.choice(20,5,replace=False)
    k=min(n,160 if n<=1000 else 256);read=np.array([rng.choice(n,k,replace=False) for _ in range(no)])
    return dst,w,exc,inc,ptr,code,read


@njit(cache=True)
def state(n,fan):
    return (np.full(n,-65.),np.zeros(n),np.zeros(n),np.zeros(n),np.zeros(n),np.zeros(n),np.zeros(n),np.ones((n,fan)),np.full((n,fan),-1000.),np.zeros(n//100),np.zeros(n,np.uint8),np.zeros(n),np.zeros(n))


@njit(cache=True)
def step(token,st,dst,w,exc,inc,ptr,code,tick,plastic,recurrent):
    v,ge,gi,adapt,fast,slow,ca,res,last,glia,sp,ne,ni=st;n=len(v);fan=dst.shape[1];count=0;bad=0;activity=np.zeros(n//100)
    for sub in range(12):
        ne[:]=0;ni[:]=0;sp[:]=0
        for i in range(n):
            ge[i]*=.74;gi[i]*=.80;adapt[i]*=.94;fast[i]*=.84;slow[i]*=.975;ca[i]*=.98
        if sub%3==0:
            for j in range(code.shape[1]):
                for k in range(code.shape[2]):ne[code[token,j,k]]=1.6
        for i in range(n):
            v[i]=(v[i]-.18*65-80*gi[i]+ge[i]*0+ne[i]*0-adapt[i])/(1+.18+gi[i]+ge[i]+ne[i])
            if v[i]>-49+min(4.,glia[i//100]):sp[i]=1;v[i]=-65;adapt[i]+=1.4;count+=1;activity[i//100]+=1
            if not math.isfinite(v[i]):bad+=1
        ne[:]=0
        if recurrent:
            for i in range(n):
                if sp[i]:
                    for k in range(fan):
                        j=dst[i,k];r=1-(1-res[i,k])*math.exp(-(tick+sub-last[i,k])/45.);q=.30*r;res[i,k]=r-q;last[i,k]=tick+sub
                        if exc[i]:
                            ne[j]+=w[i,k]*q*3
                            if plastic:w[i,k]=max(.035,w[i,k]-.002*fast[j])
                        else:ni[j]+=w[i,k]*q*3
                    if plastic:
                        for p in range(ptr[i],ptr[i+1]):
                            a=inc[p]//fan;k=inc[p]%fan
                            if exc[a]:w[a,k]=min(.45,w[a,k]+.002*fast[a]*(1+.2*ca[i]))
        for i in range(n):
            ge[i]+=ne[i];gi[i]+=ni[i]
            if sp[i]:fast[i]+=0.45;slow[i]+=0.15;ca[i]+=.05
        for j in range(len(glia)):glia[j]=.995*glia[j]+.0008*activity[j]
    return count,bad


@njit(cache=True)
def decode(st,read,rw,bias):
    f=st[4];s=st[5];p=bias.copy();k=read.shape[1]
    for j in range(len(p)):
        for z in range(k):
            i=read[j,z];p[j]+=rw[j,z]*(.75*f[i]+.65*s[i])
    p=np.exp(p-np.max(p));return p/p.sum()


@njit(cache=True)
def run(x,y,dst,w,exc,inc,ptr,code,read,rw,bias,train,plastic,recurrent,reset):
    st=state(len(w),w.shape[1]);correct=0;loss=0.;total=0;spikes=0;bad=0;eta=.16
    for t in range(len(x)):
        if reset:st=state(len(w),w.shape[1])
        c,b=step(x[t],st,dst,w,exc,inc,ptr,code,t*12,train and plastic,recurrent);spikes+=c;bad+=b
        if y[t]<0:continue
        p=decode(st,read,rw,bias);target=y[t];correct+=np.argmax(p)==target;loss-=math.log(max(1e-12,p[target]));total+=1
        if train:
            for j in range(len(p)):
                e=((1.0 if j==target else 0.0)-p[j])*eta;bias[j]+=e*.25
                for k in range(read.shape[1]):
                    i=read[j,k];rw[j,k]=min(4.,max(-4.,rw[j,k]+e*(.75*st[4][i]+.65*st[5][i])))
    return correct,loss,total,spikes,bad


def baseline(train,test,no,order):
    counts=defaultdict(Counter)
    for x,y in train:
        hist=[]
        for a,b in zip(x,y):
            hist.append(int(a))
            if b<0:continue
            for k in range(min(order-1,len(hist))+1):counts[tuple(hist[-k:]) if k else ()][int(b)]+=1
    good=total=0;loss=0.
    for x,y in test:
        hist=[]
        for a,b in zip(x,y):
            hist.append(int(a))
            if b<0:continue
            p=np.full(no,1/no)
            for k in range(min(order-1,len(hist))+1):
                ct=counts.get(tuple(hist[-k:]) if k else ())
                if ct:
                    z=sum(ct.values());p*=3/(z+3)
                    for j,c in ct.items():p[j]+=c/(z+3)
            good+=np.argmax(p)==b;loss-=math.log(max(1e-12,p[b]));total+=1
    return dict(accuracy=good/total,perplexity=math.exp(loss/total),targets=total)


def aggregate(rows):
    c,l,t,s,b=np.sum(rows,axis=0);return dict(accuracy=float(c/t),perplexity=math.exp(l/t),targets=int(t),spikes=int(s),invalid=int(b))


def experiment(n,mode,seed,epochs,control='full',save=True):
    start=time.perf_counter();vocab,data=prepare(mode);no=4 if mode=='sentence' else len(vocab)
    dst,w,exc,inc,ptr,code,read=topology(n,len(vocab),no,seed);initial=w.copy();rw=np.zeros(read.shape);bias=np.zeros(no);rng=np.random.default_rng(seed)
    args=(dst,w,exc,inc,ptr,code,read,rw,bias);plastic=control!='fixed';rec=control!='no_recurrence';reset=control=='no_history'
    def evaluate(part):return aggregate([run(x,y,*args,False,plastic,rec,reset) for x,y in part])
    before=evaluate(data[2]);curve=[]
    for epoch in range(epochs):
        tr=aggregate([run(*data[0][i],*args,True,plastic,rec,reset) for i in rng.permutation(len(data[0]))]);curve.append(dict(train=tr,validation=evaluate(data[1])))
    after=evaluate(data[2]);row=dict(neurons=n,mode=mode,seed=seed,control=control,epochs=epochs,vocab=len(vocab),contacts=int(w.size),readout_contacts=int(rw.size),changed_recurrent_contacts=int(np.count_nonzero(w!=initial)),before=before,after=after,curve=curve,baselines={str(k):baseline(data[0],data[2],no,k) for k in (1,2,3,4)},seconds=time.perf_counter()-start)
    if mode=='word' and control=='full':
        lookup={x:i for i,x in enumerate(vocab)};generated=[];st=state(n,w.shape[1]);token=lookup['<bos>']
        for t in range(24):
            step(token,st,dst,w,exc,inc,ptr,code,t*12,False,True);p=decode(st,read,rw,bias);token=int(np.argmax(p));generated.append(vocab[token])
            if vocab[token]=='<eos>':break
        row['greedy_generation']=' '.join(generated)
    if save:np.savez_compressed(f'model_{n}_{mode}_{seed}_{control}.npz',dst=dst,w=w,exc=exc,inc=inc,ptr=ptr,code=code,read=read,rw=rw,bias=bias,vocab=np.array(vocab))
    return row


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--quick',action='store_true');ap.add_argument('--epochs',type=int,default=3);a=ap.parse_args();rows=[]
    Path('corpus.json').write_text(json.dumps(corpus(),ensure_ascii=False,indent=2))
    jobs=[(100,m,42,'full') for m in ('char','syllable','word','sentence')]+[(100,'word',42,c) for c in ('fixed','no_recurrence','no_history')]+[(1000,m,42,'full') for m in ('char','syllable','word','sentence')]+[(10000,m,42,'full') for m in ('word','sentence')]+[(100,'word',s,'full') for s in (43,44)]
    if a.quick:jobs=jobs[:1]
    for n,m,s,c in jobs:
        row=experiment(n,m,s,a.epochs,c);rows.append(row);print(n,m,s,c,row['before']['accuracy'],row['after']['accuracy'],row['after']['perplexity'],row['seconds'],flush=True)
        Path('language_results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
