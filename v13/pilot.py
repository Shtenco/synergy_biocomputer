"""APEX BIO integration pilot. Uses released frozen word weights and real V9 writes."""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import sys
import numpy as np

def softmax(x):
    e=np.exp(x-x.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)

class Speech:
    def __init__(self,models):
        sys.path[:0]=[str(models/f'APEX_BIO_V{i}') for i in (3,4,7)]
        from export_models import load
        from assembly import encode
        from bio100_v2 import simulate
        self.encode=encode
        self.simulate=simulate
        self.v7=load(models/'APEX_BIO_V7/models/v4_10000_42')
        with np.load(models/'APEX_BIO_V4/word_1000_42_full.npz',allow_pickle=False) as z:
            self.v4=dict(z)
        with np.load(models/'APEX_BIO_V3/hh_language_model.npz',allow_pickle=False) as z:
            self.hh=dict(z)
        self.vocab=self.hh['vocab'].tolist()
        assert self.vocab==self.v4['vocab'].tolist() and set(self.vocab)==set(self.v7.vocab)
        self.ids={s:i for i,s in enumerate(self.vocab)}
        self.order=[self.v7.ids[s] for s in self.vocab]
        self.weights=np.array([0.,0.,1.])

    def hh_series(self,ids):
        inp=np.zeros((100,len(ids),4))
        for t,i in enumerate(ids):
            inp[self.hh['code'][i],t]=[0,t*35+2,(t+1)*35-4,550]
        r=self.simulate(self.hh,dt=.1,duration=len(ids)*35,background=0,stim=False,
                        learning=False,stochastic=False,inj=inp)
        assert r['invalid']==0
        predictions=[]
        for t in range(len(ids)):
            lo=t*35;hi=lo+35
            dend=np.clip((r['v'][lo+8:hi,:,1:4].mean(axis=(0,2))+72)/40,0,1)
            spikes=np.clip(r['spike'][lo*10:hi*10].sum(axis=0)/5,0,1)
            f=np.r_[dend,spikes]
            predictions.append(softmax(self.hh['bias']+(self.hh['readout']*f).sum(axis=1)))
        return np.array(predictions)

    def v4_series(self,ids):
        z=self.v4
        features=self.encode(np.array(ids),*(z[k] for k in ('code','pre','w','u','usage','decay')),False,True,False)
        output=[]
        for f in features:
            a=np.flatnonzero(f)
            output.append(softmax(z['bias']+(z['readout'][:,a]*f[a]).sum(axis=1,dtype=np.float64)))
        return np.array(output)

    def predictions(self,sentences):
        from language import tokens
        streams=[];labels=[]
        for first,second,_ in sentences:
            words=['<bos>',*tokens(first+' '+second,'word'),'<eos>']
            ids=[self.ids[s] for s in words]
            v7=[self.v7.predict(words[:t])[0][self.order] for t in range(1,len(words))]
            streams.append(np.stack([self.hh_series(ids[:-1]),self.v4_series(ids[:-1]),v7],axis=1))
            labels.extend(ids[1:])
        return np.concatenate(streams),np.asarray(labels)

    @lru_cache(maxsize=2048)
    def continuation(self,prompt):
        words=['<bos>',*prompt]
        out=[]
        for _ in range(16):
            ids=[self.ids[s] for s in words]
            p=np.zeros(len(self.vocab))
            if self.weights[0]:p+=self.weights[0]*self.hh_series(ids)[-1]
            if self.weights[1]:p+=self.weights[1]*self.v4_series(ids)[-1]
            if self.weights[2]:p+=self.weights[2]*self.v7.predict(words)[0][self.order]
            s=self.vocab[int(p.argmax())]
            if s=='<eos>':return tuple(out),True
            words.append(s);out.append(s)
        return tuple(out),False

def evaluate(stream,labels,weights):
    p=(stream*weights[None,:,None]).sum(axis=1)
    loss=-np.log(np.maximum(p[np.arange(len(labels)),labels],1e-15)).mean()
    return dict(targets=len(labels),correct=int((p.argmax(axis=1)==labels).sum()),nats=float(loss),perplexity=math.exp(loss))

def fit(speech,corpus):
    val,y=speech.predictions(corpus[1]); val_labels=y
    grid=[np.array([a,b,10-a-b])/10 for a in range(11) for b in range(11-a)]
    speech.weights=min(grid,key=lambda w:evaluate(val,y,w)['nats'])
    test,y=speech.predictions(corpus[2])
    metrics={n:evaluate(test,y,w) for n,w in zip(['HH','V4','V7','mix'],[*np.eye(3),speech.weights])}
    mixture=speech.weights.copy()
    candidates={'V4':np.eye(3)[1],'V7':np.eye(3)[2],'mix':mixture}
    val_scores={}
    for name,w in candidates.items():
        speech.weights=w
        speech.continuation.cache_clear()
        stories=score_stories(speech,corpus[1])
        val_scores[name]=sum(s['eos'] and s['output']==s['expected'] for s in stories)
    selected=max(candidates,key=lambda name:(val_scores[name],-evaluate(val,val_labels,candidates[name])['nats']))
    speech.weights=candidates[selected]
    speech.continuation.cache_clear()
    stories=score_stories(speech,corpus[2])
    return dict(weights_HH_V4_V7=speech.weights.tolist(),mixture_weights=mixture.tolist(),selected_for_stories=selected,
                validation_exact_stories=val_scores,test=metrics,
                exact_stories=sum(s['eos'] and s['output']==s['expected'] for s in stories),stories=stories)

def score_stories(speech,rows):
    from language import tokens
    stories=[]
    for first,expected,_ in rows:
        suffix,eos=speech.continuation(tuple(tokens(first,'word')))
        stories.append(dict(prompt=first,expected=expected,output=' '.join(suffix).replace(' .','.'),eos=eos))
    return stories


SUBJECTS=('пёс','белка','мальчик')
ENDINGS=('потом он подошёл .','потом она спряталась .','потом он рассказал .')

def speak(speech,prediction):
    if prediction is None:return dict(subject=None,text='',ending='',eos=False)
    subj=SUBJECTS[prediction]
    prompt=('днём',subj)
    out,eos=speech.continuation(prompt)
    words=prompt+out
    ending=' '.join(out[out.index('потом'):]) if 'потом' in out else ''
    return dict(subject=subj,text=' '.join(words).replace(' .','.'),ending=ending,eos=eos)

def memory_trial(speech,physical):
    sys.path.insert(0,str(physical/'APEX_BIO_V9'))
    from checkpoint import build,step,save,load
    from overwrite import make_cases
    from tempfile import TemporaryDirectory
    rows=[]
    with TemporaryDirectory() as tmp:
        for seed in (305,306,307):
            net,mask=build(seed)
            for ep,(mapping,k,new,order) in enumerate(make_cases(seed+200000,6)):
                state=np.zeros(len(mask))
                for a in order:
                    state,r=step(net,mask,state,a,mapping[a])
                    assert r['finite'] and not r['invalid']
                old=state.copy()
                state,r=step(net,mask,state,k,new)
                assert r['finite'] and not r['invalid']
                path=Path(tmp)/'memory.npz'
                save(path,net,mask,state)
                fresh=load(path,net,mask)
                assert np.array_equal(fresh,state)
                desired=list(mapping);desired[k]=new
                for name,s in [('original',old),('revised',fresh),('erased',np.zeros_like(state))]:
                    for a in range(3):
                        _,r=step(net,mask,s,a)
                        assert r['finite'] and not r['invalid']
                        result=speak(speech,r['pred'])
                        target=mapping[a] if name=='original' else desired[a]
                        rows.append(dict(seed=seed,episode=ep,key=int(a),changed=a==k,phase=name,
                                         desired_index=int(target),prediction=r['pred'],spikes=r['spikes'],
                                         memory_correct=r['pred']==target,ending_correct=result['ending']==ENDINGS[target] and result['eos'],**result))
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('models',type=Path);p.add_argument('physical',type=Path)
    p.add_argument('--output',type=Path,default=Path('pilot_results.json'))
    args=p.parse_args()
    models=args.models.resolve()
    speech=Speech(models)
    corpus=json.loads((models/'APEX_BIO_V3/corpus.json').read_text())
    metrics=fit(speech,corpus)
    rows=memory_trial(speech,args.physical.resolve())
    summary={}
    for phase in ('original','revised','erased'):
        for kind,changed in [('changed',True),('other',False)]:
            group=[r for r in rows if r['phase']==phase and r['changed']==changed]
            summary[phase+'_'+kind]=dict(n=len(group),memory=sum(r['memory_correct'] for r in group),ending=sum(r['ending_correct'] for r in group))
    args.output.write_text(json.dumps(dict(language=metrics,memory=summary,queries=rows),ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
