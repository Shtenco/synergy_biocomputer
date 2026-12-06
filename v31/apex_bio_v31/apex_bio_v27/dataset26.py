"""Balanced Russian agreement curriculum. Rendered world + acoustic teacher.
Whole triples excluded from training; no noun/gender/direction IDs passed to solver."""
import argparse,itertools,json,random,hashlib,subprocess,wave,io
from pathlib import Path
import numpy as np
NOUNS=['мяч','куб','звезда','стрела','кольцо','яйцо']; ADJ=[['красный','красная','красное'],['синий','синяя','синее']]; VERB=[['поднялся','поднялась','поднялось'],['опустился','опустилась','опустилось']]
WORDS=sum(ADJ,[])+NOUNS+sum(VERB,[]); ROLES=[0]*6+[1]*6+[2]*6
DV=176;DA=128

def teacher(n,c,a):return [ADJ[c][n//2],NOUNS[n],VERB[a][n//2]]
def make(seed=26001,train_per=8,dev_per=2,test_per=8):
 rng=random.Random(seed); combos=list(itertools.product(range(6),range(2),range(2)));held={(n,n%2,(n//2+n)%2) for n in range(6)};parts={}
 for split,nper,pool in [('train',train_per,[x for x in combos if x not in held]),('dev',dev_per,[x for x in combos if x not in held]),('test',test_per,sorted(held))]:
  rows=[]
  for j in range(nper):
   order=pool.copy();rng.shuffle(order)
   for n,c,a in order:
    words=teacher(n,c,a);rows.append({'id':f'{split}-{n}-{c}-{a}-{j}','seed':rng.getrandbits(32),'noun':n,'color':c,'action':a,'teacher':words,'text':' '.join(words).capitalize()+'.'})
  parts[split]=rows
 assert not {(r['noun'],r['color'],r['action']) for r in parts['train']}&{(r['noun'],r['color'],r['action']) for r in parts['test']}
 assert all(set(w for r in rows for w in r['teacher'])==set(WORDS) for rows in parts.values())
 return parts

def scene(row):
 rng=np.random.default_rng(row['seed']);n=row['noun'];scale=rng.uniform(.87,1.12);dx,dy=rng.uniform(-.07,.07,2);y,x=np.mgrid[-1:1:32j,-1:1:32j];u=(x-dx)/scale;v=(y-dy)/scale;r=np.hypot(u,v);a=np.abs(u);b=np.abs(v)
 forms=[.68-r,.61-np.maximum(a,b),.61+.24*np.cos(5*np.arctan2(v,u))-r,np.maximum(np.minimum(.18-a,.66-b),np.minimum(.55-v,np.minimum(v+.15,(.55-v)*.8-a))),np.minimum(.76-r,r-.44),1-np.hypot(u/.40,v/.75)]
 mask=np.clip(forms[n]*14+.5,0,1);rgb=np.array([1,.05,.07] if row['color']==0 else [.05,.07,1]);rgb=np.clip(rgb+rng.normal(0,.015,3),0,1);start=mask[...,None]*rgb;shift=3 if row['action']==1 else -3;end=np.zeros_like(start)
 if shift>0:end[shift:]=start[:-shift]
 else:end[:shift]=start[-shift:]
 return start,end

def normalized_mask(mask):
 # Fixed shape descriptors (retinal receptive fields plus geometric moments).
 # Translation and scale normalized from the observed image, not target IDs.
 from scipy.ndimage import map_coordinates
 yy,xx=np.nonzero(mask>.38);h=yy.max()-yy.min()+1;w=xx.max()-xx.min()+1;cy=(yy.min()+yy.max())/2;cx=(xx.min()+xx.max())/2
 z=np.linspace(-.94,.94,16);y,x=np.meshgrid(cy+(h/2)*z,cx+(w/2)*z,indexing='ij');q=map_coordinates(mask,[y,x],order=1,mode='constant',cval=0);q=(q>.38).astype(float)
 block=q.reshape(4,4,4,4).mean((1,3)).ravel();p=np.r_[block>.25,block>.75]
 fill=q.mean();upper=q[:8].mean();lower=q[8:].mean();center=q[6:10,6:10].mean();corner=np.mean([q[:4,:4].mean(),q[-4:,:4].mean(),q[:4,-4:].mean(),q[-4:,-4:].mean()]);v_sym=1-np.mean(abs(q-q[::-1]));h_sym=1-np.mean(abs(q-q[:,::-1]));mid=q[7:9].mean()
 features=[(w/h,[.48,.65,.85,1.05]),(fill,[.28,.45,.62,.78]),(center,[.15,.35,.6,.85]),(corner,[.05,.18,.4,.7]),(upper-lower,[-.2,-.06,.06,.2]),(v_sym,[.65,.8,.9,.96]),(h_sym,[.65,.8,.9,.96]),(mid,[.2,.4,.6,.8])]
 return np.r_[p,[v>th for v,ts in features for th in ts]].astype(np.float32)

def visual(row):
 x,y=scene(row);mask=x.max(2);p=normalized_mask(mask);mean=x.sum((0,1))/max(mask.sum(),1e-8);red=float(mean[0]>mean[2]);yy=np.arange(32);cy1=(mask.sum(1)*yy).sum()/mask.sum();m=y.max(2);cy2=(m.sum(1)*yy).sum()/m.sum();down=float(cy2>cy1)
 return np.r_[p,1-p,np.repeat([red,1-red],12),np.repeat([down,1-down],12)].astype(np.float32)

def acoustic(word,speed=140,pitch=50):
 raw=subprocess.check_output(['espeak','-v','ru','-s',str(speed),'-p',str(pitch),'--stdout',word],stderr=subprocess.DEVNULL)
 with wave.open(io.BytesIO(raw)) as w:x=np.frombuffer(w.readframes(w.getnframes()),'<i2').astype(float)/32768;sr=w.getframerate()
 hit=np.flatnonzero(np.abs(x)>.015);x=x[hit[0]:hit[-1]+1] if len(hit) else x;win=512;frames=[];freq=np.fft.rfftfreq(win,1/sr);bins=np.geomspace(80,7500,17)
 for p in np.linspace(0,max(0,len(x)-win),8):
  z=x[int(p):int(p)+win];z=np.pad(z,(0,max(0,win-len(z))))*np.hanning(win);mag=abs(np.fft.rfft(z))**2;frames.append([np.log1p(mag[(freq>=lo)&(freq<hi)].sum()*20) for lo,hi in zip(bins,bins[1:])])
 q=np.asarray(frames);return (q>np.quantile(q,.56)).astype(np.float32).ravel()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('world26.json'));p.add_argument('--seed',type=int,default=26001);p.add_argument('--train-per',type=int,default=8);p.add_argument('--dev-per',type=int,default=2);p.add_argument('--test-per',type=int,default=8);a=p.parse_args();d=make(a.seed,a.train_per,a.dev_per,a.test_per);a.output.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');print({k:len(v) for k,v in d.items()},hashlib.sha256(a.output.read_bytes()).hexdigest())
