"""Cued episodic recall via shared HH cells, then frozen cortical speech readout."""
import ctypes as ct
import itertools,json,os,tempfile
from pathlib import Path
import numpy as np
from model import Brain,F,ROOT
SUBJECTS=('пёс','белка','мальчик')
ENDINGS=('потом он подошёл.','потом она спряталась.','потом он рассказал.')

class Episode:
    def __init__(self,brain):
        self.b=brain;lib=brain.lib
        lib.cue.argtypes=[ct.c_int,ct.c_int];lib.cue.restype=None
        lib.imprint.argtypes=[F];lib.imprint.restype=None
        lib.memory_size.argtypes=[];lib.memory_size.restype=ct.c_int
        lib.memory_weights.argtypes=[F,ct.c_int];lib.memory_weights.restype=None
        self.size=lib.memory_size()
    def state(self):
        a=np.empty(self.size,np.float32);self.b.lib.memory_weights(a,0);return a
    def restore(self,a):
        if a.shape!=(self.size,) or not np.isfinite(a).all():raise ValueError('Invalid episodic state')
        self.b.lib.memory_weights(np.ascontiguousarray(a,np.float32),1)
    def phase(self,k,v):
        self.b.lib.cue(k,v)
        f=np.empty(384,np.float32);self.b.lib.token(0,0,f)
        return f[26:29].copy()
    def write(self,key,val):
        # Isolate the postsynaptic teacher event from recall of an obsolete value.
        self.b.reset()
        observed=self.phase(-2,val)+self.phase(-2,val)+self.phase(-2,-1)
        self.b.reset()
        self.phase(key,-1);self.phase(key,val);self.phase(-2,val)
        self.b.lib.imprint(np.ascontiguousarray(observed,np.float32))
        self.b.lib.cue(-1,-1)
    def read(self,key):
        self.b.reset()
        a=self.phase(key,-1)+self.phase(key,-1)+self.phase(-2,-1)+self.phase(-2,-1)
        self.b.lib.cue(-1,-1)
        pos=np.flatnonzero(a==a.max())
        return (int(pos[0]) if len(pos)==1 and a.max()>.01 else None),a.tolist()

def load_ready():
    with np.load(ROOT/'trained.npz',allow_pickle=False) as d:
        b=Brain(d['vocab'].tolist(),threads=8)
        b.restore(d['conductance'])
        return b,d['readout'],d['bias']

def benchmark():
    b,w,bias=load_ready();mem=Episode(b);blank=mem.state()
    rows=[];spoken={}
    for ep,mapping in enumerate(itertools.permutations(range(3))):
        mem.restore(blank)
        for key,value in enumerate(mapping):mem.write(key,value)
        k=ep%3;updated=(mapping[k]+1)%3;desired=list(mapping);desired[k]=updated
        for phase in ('initial','revised','erased'):
            if phase=='revised':
                mem.write(k,updated)
                state=mem.state()
                with tempfile.TemporaryDirectory() as td:
                    path=Path(td)/'state.npy';np.save(path,state);mem.restore(blank);mem.restore(np.load(path,allow_pickle=False))
            if phase=='erased':mem.restore(blank)
            for i in range(3):
                pred,signal=mem.read(i)
                if pred is not None and pred not in spoken:
                    words,stop=b.generate(w,bias,['днём',SUBJECTS[pred]])
                    spoken[pred]=dict(text=' '.join(['днём',SUBJECTS[pred],*words]).replace(' .','.'),stopped=stop)
                target=mapping[i] if phase=='initial' else desired[i]
                output=spoken.get(pred,dict(text='',stopped=False))
                rows.append(dict(ep=ep,key=i,changed=i==k,phase=phase,expected=target,prediction=pred,signal=signal,
                                 correct=pred==target,ending=output['stopped'] and output['text'].endswith(ENDINGS[target]),**output))
    summary={}
    for p in ('initial','revised','erased'):
        group=[r for r in rows if r['phase']==p]
        summary[p]=dict(n=len(group),correct=sum(r['correct'] for r in group),endings=sum(r['ending'] for r in group),
                        revised=sum(r['changed'] and r['correct'] for r in group),other=sum(not r['changed'] and r['correct'] for r in group))
    (ROOT/'memory_results.json').write_text(json.dumps(dict(summary=summary,trials=rows,spike_checks=b.statistics()),ensure_ascii=False,indent=2)+'\n')
    print(summary)
if __name__=='__main__':benchmark()
