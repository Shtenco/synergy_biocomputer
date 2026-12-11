"""Separate numerical reference: shared role features and morphology-sensitive
hashed classifier. Never used to decode or control the native pilot. Train on
exact original five documents only; future contexts sampled with known last
word and target, unseen four-word context. No claim of biological integration.
"""
import argparse,hashlib,json,random,sys,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDClassifier
import distributed72 as d
SEED=721991

def idx(s,n):return int.from_bytes(hashlib.blake2b(s.encode(),digest_size=8).digest(),'little')%n

def gram(x):
    w='^'+x.lower()+'$';out=['word:'+x]
    if x.isalpha():
        out+=['c:'+w[i:i+k] for k in (2,3,4) for i in range(max(0,len(w)-k+1))]
        out+=['s:'+x.lower()[-k:] for k in (1,2,3)];out+=['caps:'+str(x[:1].isupper())]
    else:out+=['symbol:'+x]
    return sorted(set(out))
def features(c,n,morph):
    out=defaultdict(float)
    for r,w in enumerate(reversed(c[-4:])):
        z=gram(w) if morph else ['word:'+w]
        for f in z:out[idx(f'role{r}:{f}',n)]+=1/np.sqrt(len(z))/(1+.25*r)
    # Shared hash buckets, not a separately allocated feature for every pair.
    if len(c)>=2:
        a=gram(c[-2]) if morph else ['word:'+c[-2]];b=gram(c[-1]) if morph else ['word:'+c[-1]]
        a=sorted(a,key=lambda x:idx(x,2**31))[:5];b=sorted(b,key=lambda x:idx(x,2**31))[:5]
        for v in a:
            for w in b:out[idx('cross:'+v+':'+w,n)]+=1/np.sqrt(len(a)*len(b))
    return out

def sparse(rows,n,morph):
    data=[];cols=[];ptr=[0]
    for c in rows:
        f=features(c,n,morph)
        for k,v in sorted(f.items()):cols.append(k);data.append(v)
        ptr.append(len(cols))
    return csr_matrix((np.array(data,np.float32),np.array(cols,np.int32),np.array(ptr,np.int32)),shape=(len(rows),n))
def windows(seqs):
    return [(tuple(s[max(0,i-4):i]),s[i]) for s in seqs for i in range(1,len(s))]
def tables(rows):
    tb=[defaultdict(Counter) for _ in range(5)]
    for c,y in rows:
        for k in range(min(4,len(c))+1):tb[k][c[-k:] if k else ()][y]+=1
    return tb

def ranked(q):return sorted(q,key=lambda w:(-q[w],w))
def backoff(c,tb,k):
    for j in range(min(k,len(c)),0,-1):
        q=tb[j].get(c[-j:])
        if q:return ranked(q)[:5]
    return ranked(tb[0][()])[:5]
def plan_score(plan):
    D=10;K=3;ts=plan['train'];hs=plan['test'];labs=plan['labels'];ix={w:i for i,w in enumerate(labs)}
    def enc(row):
        p,c,_=row;v=np.zeros(D*D,np.float32);v[[a*D+b for a in d.code(p,'prev',D,K) for b in d.code(c,'cur',D,K)]]=1;return v
    X=np.array([enc(r) for r in ts]);Y=np.eye(len(labs),dtype=np.float32)[[ix[z[2]] for z in ts]];tot=X.sum(0);C=X.T@Y
    # Conditional spike-association and discriminative correlation analogues.
    W=C/np.maximum(tot[:,None],1);prior=Y.sum(0);V=C/np.maximum(prior,1)-(tot[:,None]-C)/np.maximum(len(ts)-prior,1)
    # Numeric upper-bound reference with the SAME distributed basis, ridge fit.
    R=np.linalg.solve(X.T@X+np.eye(D*D,dtype=np.float32)*.5,X.T@Y)
    output=[]
    for group,rr in [('train',ts),('held_out',hs)]:
        for z in rr:
            v=enc(z);pred={}
            for name,M in [('conditional',W),('contrastive',V),('ridge',R)]:
                q=v@M;pred[name]=[labs[j] for j in np.argsort(-q,kind='stable')[:5]]
            output.append(dict(group=group,context=z[:2],target=z[2],rank=pred))
    counts=Counter(tuple(v) for v in X.tolist());return dict(mixed_features=D*D,training=len(ts),held_out=len(hs),labels=len(labs),distinct_train_codes=len(counts),max_code_collision=max(counts.values()),scores=score(output),rows=output)

def score(rows):
    out={}
    for group in sorted({r['group'] for r in rows}):
        rr=[z for z in rows if z['group']==group];out[group]={'n':len(rr)}
        for k in rr[0]['rank']:
            out[group][k]={'top1':sum(bool(z['rank'][k]) and z['rank'][k][0]==z['target'] for z in rr),'top5':sum(z['target'] in z['rank'][k] for z in rr)}
    return out

def main(a):
    start=time.monotonic();a.out.mkdir(exist_ok=False,parents=True);tr=d.sequences(a.log);train=windows(tr);assert len(train)==1991;tb=tables(train)
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'synergy_v60/lexical'))
    from long51 import corpus
    from long54_full import stream
    orig=[stream(z) for z in corpus(53411)[0]];assert orig[:len(tr)]==tr
    pool=list(dict.fromkeys((c,y) for c,y in train if len(c)==4));future=list(dict.fromkeys((c,y) for c,y in windows(orig[len(tr):]) if len(c)==4 and c not in tb[4] and c[-1:] in tb[1] and y in tb[0][()]))
    rng=random.Random(SEED);rows=[];sizes={}
    for group,src in [('trained_single',[z for z in pool if len(tb[1][z[0][-1:]])==1]),('trained_ambiguous',[z for z in pool if len(tb[1][z[0][-1:]])>1 and len(tb[4][z[0]])==1]),('future_novel_context',future)]:
        sizes[group]=len(src)
        for c,y in rng.sample(src,min(a.each,len(src))):rows.append(dict(group=group,context=list(c),target=y,rank={'bigram':backoff(c,tb,1),'ngram4':backoff(c,tb,4)}))
    Y=np.array([y for _,y in train]);C=[c for c,y in train];Q=[r['context'] for r in rows];vocab=sorted(set(Y.tolist()))
    for morph,tag in [(False,'hashed_lexical'),(True,'hashed_subword')]:
        X=sparse(C,a.dim,morph);T=sparse(Q,a.dim,morph)
        model=SGDClassifier(loss='log_loss',alpha=.0001,max_iter=20,tol=None,random_state=SEED,learning_rate='optimal',n_jobs=1,shuffle=True,average=True);model.fit(X,Y)
        scores=model.decision_function(T);order=np.argsort(-scores,axis=1,kind='stable')[:,:5]
        for r,ids in zip(rows,order):r['rank'][tag]=[str(model.classes_[j]) for j in ids]
        print('MODEL',tag,'weights',model.coef_.shape,'sparse_nnz',X.nnz,flush=True)
    out=dict(scope=__doc__,seed=SEED,training_pairs=len(train),training_documents=len(tr),future_documents=len(orig)-len(tr),vocab=len(vocab),feature_buckets=a.dim,epochs=20,pool_sizes=sizes,score=score(rows),rows=rows,physical_plan_reference=plan_score(json.loads(a.plan.read_text())),elapsed_s=time.monotonic()-start)
    (a.out/'result.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps(out['score'],ensure_ascii=False));print('SHARED CODE',out['physical_plan_reference']['scores'],out['physical_plan_reference']['distinct_train_codes'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--log',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--dim',type=int,default=2048);p.add_argument('--each',type=int,default=100);main(p.parse_args())
