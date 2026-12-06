"""Acoustic envelope features from actual synthesized Russian waveforms.
All thresholds fitted on training audio only. No word ID in inference features."""
from dataset26 import WORDS
import io,wave,subprocess
import numpy as np
TRAIN_VOICES=[(112,40),(125,48),(140,56),(155,42),(170,50),(185,58),(132,65),(162,35)]
DEV_VOICES=[(148,61),(178,38)]
TEST_VOICES=[(106,53),(193,47),(136,33),(167,68)]

def waveform(word,speed,pitch):
 b=subprocess.check_output(['espeak','-v','ru','-s',str(speed),'-p',str(pitch),'--stdout',word],stderr=subprocess.DEVNULL)
 with wave.open(io.BytesIO(b)) as f:x=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype(float)/32768;sr=f.getframerate()
 # Exclude trailing silence; keep consonantal low-energy regions.
 x=np.trim_zeros(x);hit=np.flatnonzero(abs(x)>.008);x=x[max(0,hit[0]-sr//100):min(len(x),hit[-1]+sr//100+1)] if len(hit) else x
 return x,sr

def envelope(word,speed,pitch,kind=0):
 x,sr=waveform(word,speed,pitch);x=np.r_[x[0],x[1:]-.95*x[:-1]];W=512;hop=110;freq=np.fft.rfftfreq(W,1/sr);hz=700*(np.exp(np.linspace(np.log1p(100/700),np.log1p(7600/700),18))-1)
 filt=np.maximum(0,np.minimum((freq[None,:]-hz[:-2,None])/(hz[1:-1,None]-hz[:-2,None]),(hz[2:,None]-freq[None,:])/(hz[2:,None]-hz[1:-1,None])))
 x=np.pad(x,(W//2,W//2));frames=[]
 for i in range(0,len(x)-W+1,hop):
  z=x[i:i+W]*np.hanning(W);power=abs(np.fft.rfft(z))**2;frames.append(np.log(np.maximum(filt@power,1e-8)))
 a=np.asarray(frames);a-=a.mean(1,keepdims=True)
 if kind==1:a-=a.mean(0,keepdims=True)
 if kind==2:
  # Retain relative energy plus coarse frequency differences; reduce pitch.
  a=np.stack([a[:,max(0,j-1):min(16,j+2)].mean(1) for j in range(16)],axis=1)
 pos=np.linspace(0,len(a),9);rows=[]
 for j in range(8):
  lo=int(np.floor(pos[j]));hi=max(lo+1,int(np.ceil(pos[j+1])));rows.append(a[lo:hi].mean(0))
 return np.asarray(rows).ravel()

def feature_sets(kind):
 out={}
 for name,voices in [('train',TRAIN_VOICES),('dev',DEV_VOICES),('test',TEST_VOICES)]:
  out[name]=(np.stack([envelope(w,s,p,kind) for w in WORDS for s,p in voices]),np.repeat(np.arange(len(WORDS)),len(voices)))
 return out

def nearest(train,labels,test):
 c=np.stack([train[labels==j].mean(0) for j in range(len(WORDS))]);return ((test[:,None,:]-c[None,:,:])**2).sum(2).argmin(1)
