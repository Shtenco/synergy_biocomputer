"""Safe JSON/NPZ persistence for trained V7 predictors, no pickle."""
from collections import Counter,defaultdict
from pathlib import Path
import json,math
import numpy as np
from predictive import Brain,Bank,NAMES,Network,base_data,delay_data


def save(brain,path):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    model=dict(vocab=brain.vocab,nearest=brain.nearest,prior=brain.prior.tolist(),count=brain.count.tolist(),novelty=brain.novelty,global_gate=brain.global_gate.tolist(),gate={k:v.tolist() for k,v in brain.gate.items()},banks={n:[[list(k),[[int(j),float(v)] for j,v in sorted(c.items())]] for k,c in sorted(bank.edges.items(),key=lambda z:repr(z[0]))] for n,bank in brain.banks.items()},has_neural=brain.net is not None)
    (path/'state.json').write_text(json.dumps(model,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    if brain.net is not None:
        np.savez_compressed(path/'neural.npz',**{k:getattr(brain.net,k) for k in ('code','pre','w','u','usage','decay')})


def load(path):
    path=Path(path);m=json.loads((path/'state.json').read_text(encoding='utf8'));b=Brain.__new__(Brain)
    b.vocab=m['vocab'];b.ids={w:i for i,w in enumerate(b.vocab)};b.n=len(b.vocab);b.nearest=m['nearest'];b.prior=np.array(m['prior']);b.count=np.array(m['count']);b.novelty=m['novelty'];b.global_gate=np.array(m['global_gate']);b.gate=defaultdict(lambda:np.ones(len(NAMES)),{k:np.array(v) for k,v in m['gate'].items()});b.banks={n:Bank() for n in NAMES}
    for n,rows in m['banks'].items():
        for k,c in rows:b.banks[n].edges[tuple(k)]=Counter(dict(c))
    b.cache={};b.predcache={};b.use=Counter();b.semantic=defaultdict(Counter);b.net=None
    if m['has_neural']:
        b.net=Network.__new__(Network)
        with np.load(path/'neural.npz',allow_pickle=False) as z:
            for k in z.files:setattr(b.net,k,z[k])
        b.net.n=len(b.net.w)
    return b

if __name__=='__main__':
    rows=[]
    for task,seed,modules in [('v4',42,1),('v4',42,10),('v4',42,100),('delay',42,1),('delay',43,1),('delay',44,1)]:
        parts,mark=(base_data(),None) if task=='v4' else delay_data(seed)
        b=Brain(parts[0],seed,modules);b.calibrate(parts[1]);path=Path('models')/f'{task}_{100*modules}_{seed}';save(b,path);c=load(path);max_error=0.;targets=0
        for part in parts[2:]:
            for s in part:
                for t in range(1,len(s)):
                    x=b.predict(s[:t])[0];y=c.predict(s[:t])[0];max_error=max(max_error,float(np.max(np.abs(x-y))));assert np.allclose(x,y,atol=1e-12,rtol=0) and x.argmax()==y.argmax();targets+=1
        rows.append(dict(task=task,seed=seed,neurons=100*modules,targets=targets,max_probability_error=max_error,accuracy=[c.score(part,mark=mark)['accuracy'] for part in parts[2:]],bytes=sum(f.stat().st_size for f in path.iterdir())));print(rows[-1],flush=True);Path('model_roundtrip.json').write_text(json.dumps(rows,indent=2))
