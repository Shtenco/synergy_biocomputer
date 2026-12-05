"""V7 hybrid sparse predictive system. Symbolic scaffolds + V4 reduced cells.
No backpropagation/dense matrix products. Not a full physiological brain model.
"""
import math,json,random,sys,os
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,os.environ.get('BIO_V4',str(Path(__file__).resolve().parent.parent/'APEX_BIO_V4')))
from v3_language import corpus,tokens
from assembly import Network,encode
NAMES=('sensory','phonological','lexical','semantic','hippocampus','prefrontal','cerebellum','neural')

def base_data():
    return [[['<bos>']+tokens(a+' '+b,'word')+['<eos>'] for a,b,_ in p] for p in corpus()]

def delay_data(seed):
    r=random.Random(seed);d=base_data();subjects={s[2]:s[7] for p in d for s in p}
    # V4 grammar: bos,time,subject,verb,object,.,then,pronoun,verb,.,eos.
    assert len(subjects)==8 and len(set(subjects.values()))==2
    pool=sorted({s[4] for p in d for s in p});mark=d[0][0][6];seen=set()
    def part(n,lengths):
        out=[]
        for i in range(n):
            sub=sorted(subjects)[i%len(subjects)]
            while True:
                s=['<bos>',sub]+r.choices(pool,k=r.choice(lengths))+[mark,subjects[sub],'<eos>'];k=tuple(s)
                if k not in seen:seen.add(k);out.append(s);break
        r.shuffle(out);return out
    return [part(240,[4,6,8]),part(80,[4,6,8]),part(160,[4,6,8]),part(160,[12,20])],mark

def examples(part,mark=None):
    for s in part:
        for t in range(1,len(s)):
            yield s[:t],s[t],bool(mark and s[t-1]==mark)

class Bank:
    def __init__(self):self.edges=defaultdict(Counter)
    def add(self,keys,y,gain):
        for k in set(keys):self.edges[k][y]+=gain
    def predict(self,keys,prior):
        out=np.zeros(len(prior));total=0.
        for k in set(keys):
            c=self.edges.get(k)
            if not c:continue
            n=sum(c.values());confidence=n/(n+3.)
            p=prior*2/(n+2)
            for j,v in c.items():p[j]+=v/(n+2)
            # Reward context specificity; long keys are still regularized.
            a=confidence*(.05+max(0.,1.-(-float(np.sum(p*np.log(np.maximum(p,1e-15)))))/math.log(len(p))))
            out+=a*p;total+=a
        return (out/total if total else prior.copy()),total

class Brain:
    def __init__(self,train,seed=42,modules=1,neural=True,novelty=True):
        self.vocab=sorted({x for s in train for x in s}|{'<unk>'});self.ids={x:i for i,x in enumerate(self.vocab)};self.n=len(self.ids)
        self.prior=np.full(self.n,1/self.n);self.count=np.ones(self.n);self.banks={n:Bank() for n in NAMES};self.semantic=defaultdict(Counter);self.nearest={};self.novelty=novelty
        for s in train:
            for j,w in enumerate(s):
                for k in (-2,-1,1,2):
                    if 0<=j+k<len(s):self.semantic[w][(k,s[j+k])]+=1
        def sim(a,b):
            x=self.semantic[a];y=self.semantic[b];return sum(v*y[k] for k,v in x.items())/(1e-9+math.sqrt(sum(v*v for v in x.values())*sum(v*v for v in y.values())))
        for a in self.vocab:
            self.nearest[a]=max((b for b in self.vocab if a!=b),key=lambda b:(sim(a,b),b))
        self.net=Network(modules,self.n,seed) if neural else None;self.cache={};self.predcache={};self.gate=defaultdict(lambda:np.ones(len(NAMES)));self.global_gate=np.ones(len(NAMES));self.use=Counter()
        if self.net:
            net=self.net;r=np.random.default_rng(seed)
            for _ in range(2):
                for j in r.permutation(len(train)):
                    x=np.array([self.ids.get(w,self.ids['<unk>']) for w in train[j][:-1]],np.int64)
                    encode(x,net.code,net.pre,net.w,net.u,net.usage,net.decay,True,True,False)
        for h,y,_ in examples(train):
            yi=self.ids[y];keys=self.keys(h);gain=1.
            if novelty:
                p,_=self.banks['cerebellum'].predict(keys['cerebellum'],self.prior);gain+=.15*min(4.,-math.log(max(p[yi],1e-12)))
            for name in NAMES:self.banks[name].add(keys[name],yi,gain)
            self.count[yi]+=1;self.prior=self.count/self.count.sum()
        self.cache.clear()

    def neural_keys(self,h):
        if not self.net:return []
        key=tuple(h)
        if key in self.cache:return self.cache[key]
        n=self.net;x=np.array([self.ids.get(w,self.ids['<unk>']) for w in h],np.int64)
        f=encode(x,n.code,n.pre,n.w,n.u,n.usage,n.decay,False,True,False)[-1];active=np.flatnonzero(f[:n.n]);trace=np.flatnonzero(f[n.n:]);tr=sorted(trace,key=lambda i:(-float(f[n.n+i]),i))[:12]
        # Limit routed cells per region budget. No direct token id in neural keys.
        z=[('s',int(i)) for i in active[:24]]+[('t',int(i)) for i in tr];self.cache[key]=z;return z

    def keys(self,h):
        w=h[-1];a=h[1] if len(h)>1 else '<bos>';b=h[2] if len(h)>2 else '<bos>';v=self.nearest.get(w,'<unk>');aa=self.nearest.get(a,'<unk>');sy=tokens(w,'syllable')
        return dict(sensory=[('prefix',w[:2]),('suffix',w[-2:]),('last',w[-1:])],phonological=[('first',sy[0]),('last',sy[-1]),('length',len(sy))] if sy else [],lexical=[tuple(h[-k:]) for k in (1,2) if len(h)>=k],semantic=[('near',v),('anchor',aa,w),('near_pair',self.nearest.get(h[-2],'<unk>') if len(h)>1 else '<bos>',v)],hippocampus=[('early',a,w),('early2',b,w),('episode',a,b,w)],prefrontal=[('skip',h[-k],w) for k in (3,4,6,8,12) if len(h)>=k]+[('phase',min(len(h),12),w)],cerebellum=[tuple(h[-k:]) for k in range(1,min(8,len(h))+1)],neural=self.neural_keys(h))

    def predict(self,h,mode='full',track=False):
        key=tuple(h)
        if key not in self.predcache:
            ks=self.keys(h);p=[];confidence=[]
            for name in NAMES:
                pr,c=self.banks[name].predict(ks[name],self.prior);p.append(pr);confidence.append(c)
            self.predcache[key]=(np.array(p),np.array(confidence))
        p,conf=self.predcache[key];available=conf>0
        if mode=='no_memory':available[[3,4,5,7]]=False
        if mode=='no_neural':available[7]=False
        if mode=='no_hippocampus':available[4]=False
        if mode=='no_semantic':available[3]=False
        if mode=='no_prefrontal':available[5]=False
        if mode=='no_prefix':available[[3,4]]=False
        if mode=='neural_only':available[:7]=False
        if mode=='cerebellum':available[:]=False;available[6]=conf[6]>0
        if not available.any():return self.prior.copy(),p,available
        w=np.ones(len(NAMES)) if mode=='uniform' else np.sqrt(self.global_gate*self.gate.get(h[-1],np.ones(len(NAMES))))
        w*=available;w*=np.sqrt(np.maximum(conf,.001));w/=w.sum()
        # Sparse routing: three highest-scoring available banks.
        if mode not in ('uniform','cerebellum','neural_only'):
            keep=np.argsort(w)[-3:];mask=np.zeros(len(w));mask[keep]=1;w*=mask;w/=w.sum()
        if track:
            for i in np.flatnonzero(w):self.use[NAMES[i]]+=1
        return sum(w[i]*p[i] for i in range(len(w))),p,available

    def calibrate(self,val):
        # Observed next token is the self-supervised reward signal; no class labels.
        for h,y,_ in examples(val):
            _,p,avail=self.predict(h);yi=self.ids.get(y,self.ids['<unk>']);like=p[:,yi];gain=np.exp(.18*np.log(np.maximum(like,1e-12)));gain=np.where(avail,gain,1.)
            for w in (self.global_gate,self.gate[h[-1]]):
                w*=gain;w/=max(w.max(),1e-20);np.maximum(w,.02,out=w)
        self.cache.clear()

    def score(self,part,mode='full',mark=None):
        n=good=critical=cgood=0;loss=closs=0.;self.use.clear()
        for h,y,c in examples(part,mark):
            yi=self.ids.get(y,self.ids['<unk>']);p,_,_=self.predict(h,mode,True);ok=int(np.argmax(p)==yi);ll=-math.log(max(p[yi],1e-15));good+=ok;n+=1;loss+=ll
            if c:critical+=1;cgood+=ok;closs+=ll
        return dict(accuracy=good/n,perplexity=math.exp(loss/n),correct=good,targets=n,critical_accuracy=cgood/critical if critical else None,critical_correct=cgood,critical_targets=critical,critical_perplexity=math.exp(closs/critical) if critical else None,routes=dict(self.use))

    def generate(self,prefix,max_tokens=20):
        h=list(prefix)
        for _ in range(max_tokens):
            p,_,_=self.predict(h);w=self.vocab[int(np.argmax(p))]
            if w=='<eos>':break
            h.append(w)
        return ' '.join(h[1:])

def ngram(train,test,order,mark=None):
    vocab=sorted({w for s in train for w in s}|{'<unk>'});ids={x:i for i,x in enumerate(vocab)};ct=defaultdict(Counter)
    for h,y,_ in examples(train):
        for k in range(min(order-1,len(h))+1):ct[tuple(h[-k:]) if k else ()][ids[y]]+=1
    n=good=critical=cgood=0;loss=closs=0.
    for h,y,c in examples(test,mark):
        p=np.full(len(vocab),1/len(vocab));yi=ids.get(y,ids['<unk>'])
        for k in range(min(order-1,len(h))+1):
            z=ct.get(tuple(h[-k:]) if k else ())
            if z:
                total=sum(z.values());p*=3/(total+3)
                for j,v in z.items():p[j]+=v/(total+3)
        ok=int(p.argmax()==yi);ll=-math.log(max(p[yi],1e-15));n+=1;good+=ok;loss+=ll
        if c:critical+=1;cgood+=ok;closs+=ll
    return dict(accuracy=good/n,perplexity=math.exp(loss/n),correct=good,targets=n,critical_accuracy=cgood/critical if critical else None,critical_correct=cgood,critical_targets=critical,critical_perplexity=math.exp(closs/critical) if critical else None)

if __name__=='__main__':
    results=[]
    for name,seed,modules in [('v4',42,1),('v4',42,10),('v4',42,100),('delay',42,1),('delay',43,1),('delay',44,1)]:
        parts,mark=(base_data(),None) if name=='v4' else delay_data(seed)
        b=Brain(parts[0],seed,modules);b.calibrate(parts[1]);row=dict(task=name,seed=seed,reduced_cells=100*modules,splits=list(map(len,parts)),synapses={n:sum(len(c) for c in x.edges.values()) for n,x in b.banks.items()},results=[])
        for test in parts[2:]:
            x={m:b.score(test,m,mark) for m in ('full','uniform','no_memory','no_neural','neural_only','cerebellum','no_hippocampus','no_semantic','no_prefrontal','no_prefix')};x.update({f'ngram{k}':ngram(parts[0]+parts[1],test,k,mark) for k in (2,4,6,9)});row['results'].append(x)
        if name=='v4':row['generation']=b.generate(['<bos>'])
        results.append(row);Path('predictive_results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2));print(name,seed,modules,[(x['full']['accuracy'],x['full']['critical_accuracy'],x['ngram9']['accuracy'],x['ngram9']['critical_accuracy']) for x in row['results']],flush=True)
