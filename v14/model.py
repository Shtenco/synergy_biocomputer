"""Full population advances for each word. Only ion rate curves are tabulated."""
import ctypes as ct
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
F=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')

class Brain:
    def __init__(self,vocab,cells=500000,steps=16,dt=.125,seed=42,threads=4):
        if cells<640 or cells%5 or steps<1 or not 0<dt<=.15:raise ValueError('Invalid simulation configuration')
        self.vocab=list(vocab)
        self.ids={w:i for i,w in enumerate(vocab)}
        self.cells=cells
        self.lib=ct.CDLL(str(ROOT/'hh.so'))
        self.lib.init.argtypes=[ct.c_int,ct.c_int,ct.c_int,ct.c_float,ct.c_int,ct.c_int]
        self.lib.token.argtypes=[ct.c_int,ct.c_int,F]
        self.lib.weights.argtypes=[F,ct.c_int]
        self.lib.counts.argtypes=[I]
        for name in ('init','reset','weights','token','counts'):getattr(self.lib,name).restype=None
        self.lib.init(cells,len(vocab),steps,dt,seed,threads)
        self.reset()
    def reset(self):
        self.lib.reset()
        self.previous=np.zeros(384,np.float32)
        self.slow=np.zeros(384,np.float32)
    def encode(self,word,learn=False):
        f=np.empty(384,np.float32)
        self.lib.token(self.ids.get(word,self.ids['<unk>']),int(learn),f)
        x=np.r_[f,self.previous,self.slow]
        self.previous=f
        self.slow=.8*self.slow+.2*f
        return x
    def weights(self):
        a=np.empty(self.cells,np.float32)
        self.lib.weights(a,0)
        return a
    def restore(self,a):
        if a.shape!=(self.cells,):raise ValueError('Wrong checkpoint dimensions')
        self.lib.weights(np.ascontiguousarray(a,np.float32),1)
    def statistics(self):
        a=np.zeros(2,np.int32);self.lib.counts(a)
        return dict(distinct_spiking_cells=int(a[0]),invalid_cells=int(a[1]))
    def generate(self,readout,bias,prompt,limit=16):
        self.reset()
        for w in ['<bos>',*prompt]:x=self.encode(w)
        out=[]
        for _ in range(limit):
            i=int(np.argmax((readout*x).sum(axis=1)+bias))
            w=self.vocab[i]
            if w=='<eos>':return out,True
            out.append(w);x=self.encode(w)
        return out,False
