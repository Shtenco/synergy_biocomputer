"""Offline capacity and decoding reference; not a native speech decoder.
Compare deterministic shared sparse word codes. No per-context feature or target
is used to allocate the codes. The frozen V72 200/40 split remains untouched.
The full vocabulary is known in advance (as in the native input allocation).
The test set is used only to report metrics, never to fit or select gains.
"""
import argparse, itertools, hashlib, math, json, random, sys
from pathlib import Path
from collections import Counter
import numpy as np
from distributed72 import code, sequences, SEED

def design(d,k,vocab,injective):
    maps={}
    for role in ('prev','cur'):
        if injective:
            cs=list(itertools.combinations(range(d),k));assert len(cs)>=len(vocab)
            random.Random(f'{SEED}:{role}:{d}:{k}').shuffle(cs)
            maps[role]=dict(zip(sorted(vocab),cs))
        else:maps[role]={w:tuple(sorted(code(w,role,d,k))) for w in vocab}
    return maps

def vector(p,m,d):
    x=np.zeros(d*d,np.float64);x[[a*d+b for a in m['prev'][p[0]] for b in m['cur'][p[1]]]]=1;return x

def evaluate(plan,vocab,allpairs,d,k,injective):
    maps=design(d,k,vocab,injective);labs=plan['labels'];ix={w:i for i,w in enumerate(labs)}
    X=np.array([vector(r,maps,d) for r in plan['train']]);Y=np.eye(len(labs))[[ix[z[2]] for z in plan['train']]];T=np.array([vector(r,maps,d) for r in plan['test']]);U=X.sum(0);C=X.T@Y;prior=Y.sum(0)
    W={'conditional':C/np.maximum(U[:,None],1),'contrastive':C/np.maximum(prior,1)-(U[:,None]-C)/np.maximum(len(X)-prior,1),'ridge':np.linalg.solve(X.T@X+.5*np.eye(d*d),C)}
    # Rank ties in label order. This reference is offline, not a spike output.
    scores={}
    for tag,xx,rr in [('train',X,plan['train']),('held_out',T,plan['test'])]:
        scores[tag]={}
        gold=np.array([ix[r[2]] for r in rr]);
        for name,w in W.items():
            order=np.argsort(-(xx@w),axis=1,kind='stable');scores[tag][name]={'top1':int(np.sum(order[:,0]==gold)),'top5':int(np.sum(np.any(order[:,:5]==gold[:,None],axis=1)))}
    keys=lambda p:(maps['prev'][p[0]],maps['cur'][p[1]])
    pairs=Counter(keys(p) for p in allpairs); traincodes=Counter(keys(p) for p in plan['train']);unseen=sum(keys(p) not in traincodes for p in plan['test'])
    return dict(dim=d,active=k,code_capacity=math.comb(d,k),role_features=2*d,mixed_features=d*d,active_mixed=k*k,injective=injective,word_types=len(vocab),word_codes={r:len(set(m.values())) for r,m in maps.items()},distinct_pairs=len(allpairs),distinct_pair_codes=len(pairs),max_pair_alias=max(pairs.values()),distinct_train_codes=len(traincodes),held_out_codes_not_in_train=unseen,scores=scores)

def main(a):
    p=json.loads(a.plan.read_text());seqs=sequences(a.log);sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'synergy_v60/lexical'))
    from long51 import corpus
    from long54_full import stream
    orig=[stream(z) for z in corpus(53411)[0]];assert orig[:len(seqs)]==seqs
    vocab=set(w for s in orig for w in s);pairs=sorted({(v,w) for s in seqs for v,w in zip(s,s[1:])});rows=[]
    for d,k,injective in [(10,3,False),(16,4,False),(16,4,True),(20,4,True)]:
        r=evaluate(p,vocab,pairs,d,k,injective);rows.append(r);print(json.dumps(r,ensure_ascii=False),flush=True)
    a.out.write_text(json.dumps({'scope':__doc__,'training':len(p['train']),'held_out':len(p['test']),'rows':rows},ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--log',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
