"""One online unsupervised plasticity pass; supervised local decoder on recorded features."""
import json, math, re, time, hashlib, resource
from pathlib import Path
import numpy as np
from model import Brain,ROOT

def tokens(s):return re.findall(r'[а-яё]+|[.!?]',s.lower())
def metric(x,y,W,b):
    good=0;loss=0.
    for feature,t in zip(x,y):
        logits=(W*feature).sum(axis=1)+b
        logits=logits-logits.max()
        loss+=math.log(np.exp(logits).sum())-logits[t]
        good+=int(logits.argmax()==t)
    return dict(n=len(y),correct=good,perplexity=math.exp(loss/len(y)),nats=float(loss/len(y)))
def record(brain,part,learn=False):
    features=[];labels=[]
    for a,b,_ in part:
        seq=['<bos>',*tokens(a+' '+b),'<eos>']
        brain.reset()
        for word,target in zip(seq,seq[1:]):
            features.append(brain.encode(word,learn));labels.append(brain.ids[target])
    return np.stack(features),np.array(labels)
def train():
    start=time.monotonic();raw=(ROOT/'corpus.json').read_bytes();parts=json.loads(raw)
    vocab=sorted(set(['<bos>','<eos>','<unk>']+[w for a,b,_ in parts[0] for w in tokens(a+' '+b)]))
    cfg=dict(cells=500000,steps=16,dt=.125,seed=42,threads=8)
    brain=Brain(vocab,**cfg);initial=brain.weights()
    x,y=record(brain,parts[0],True)
    trained=brain.weights()
    np.savez_compressed(ROOT/'training_snapshot.npz',x=x,y=y,conductance=trained)
    stat=brain.statistics()
    print('physical training complete',stat,flush=True)
    xv,yv=record(brain,parts[1])
    # A fixed floor prevents quiet populations from dominating the decoder.
    mean=x.mean(axis=0);scale=np.maximum(x.std(axis=0),.06)
    xx=(x-mean)/scale;vv=(xv-mean)/scale
    W=np.zeros((len(vocab),x.shape[1]),np.float32);b=np.zeros(len(vocab),np.float32)
    gen=np.random.default_rng(1701);best=float('inf');trace=[]
    for epoch in range(1,41):
        rate=.24/math.sqrt(epoch)
        for j in gen.permutation(len(y)):
            f=xx[j];logits=(W*f).sum(axis=1)+b
            e=np.exp(logits-logits.max());e/=-e.sum();e[y[j]]+=1
            # Normalized online delta, local to each output-feature contact.
            W+=rate/(1+float((f*f).sum())/8)*e[:,None]*f
            b+=.025*rate*e
        cur=metric(vv,yv,W,b);trace.append(cur)
        if cur['nats']<best:
            best=cur['nats'];chosen=epoch
            out=W.copy()/scale;bias=b.copy()-(out*mean).sum(axis=1)
    np.savez_compressed(ROOT/'trained.npz',conductance=trained,readout=out,bias=bias,vocab=np.array(vocab))
    xt,yt=record(brain,parts[2]);frozen=metric(xt,yt,out,bias)
    np.savez_compressed(ROOT/'test_features.npz',features=xt,labels=yt)
    result=dict(config=cfg,corpus_sha256=hashlib.sha256(raw).hexdigest(),train_stories=len(parts[0]),validation_stories=len(parts[1]),test_stories=len(parts[2]),train_targets=len(y),vocab_size=len(vocab),
                inputs_per_step=len(vocab),training_activity=stat,all_activity=brain.statistics(),decoder_epoch=chosen,validation_curve=trace,
                test=frozen,train=metric(x,y,out,bias),changed_e_synapses=int((initial!=trained).sum()),max_weight_delta=float((trained-initial).max()),mean_weight_delta=float((trained-initial).mean()),
                test_untrained_decoder=metric(xt,yt,np.zeros_like(out),np.zeros_like(bias)),
                checkpoint_sha256=hashlib.sha256((ROOT/'trained.npz').read_bytes()).hexdigest(),
                wall_seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    assert result['all_activity']['invalid_cells']==0 and np.isfinite(out).all()
    (ROOT/'training.json').write_text(json.dumps(result,indent=2)+'\n')
    print(frozen,flush=True)
if __name__=='__main__':train()
