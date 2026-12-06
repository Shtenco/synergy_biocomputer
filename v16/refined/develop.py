"""Ground spoken Russian words in visual and motion experiences, without token input."""
import argparse,ctypes as C,hashlib,json,subprocess,time
from pathlib import Path
import numpy as np
from scipy.io import wavfile
ROOT=Path(__file__).resolve().parent
WORDS=['мяч','куб','кольцо','вверх','вниз','стой']
class Brain:
 def __init__(self,n,seed):
  self.n=n;self.h=n//2;self.lib=C.CDLL(str(ROOT/'core.so'));f=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
  for name,args in [('init',[C.c_int]*3),('trial',[f,f,C.c_int,C.c_int,f]),('learn',[f,C.c_float]),('save',[f]),('load',[f]),('stats',[i])]:
   fn=getattr(self.lib,name);fn.argtypes=args;fn.restype=None
  self.lib.init(n,seed,5);self.zero=np.zeros(self.h,np.float32)
 def trial(self,visual=None,audio=None,bridge=True,steps=40):
  out=np.empty(self.n,np.float32);self.lib.trial(self.zero if visual is None else visual,self.zero if audio is None else audio,steps,int(bridge),out);return out
 def weights(self):
  w=np.empty(self.h*64,np.float32);self.lib.save(w);return w
 def restore(self,w):self.lib.load(np.ascontiguousarray(w,np.float32))
 def stats(self):
  a=np.zeros(3,np.int32);self.lib.stats(a);return dict(active_cells=int(a[0]),invalid_soma_cells=int(a[1]),changed_bridge_contacts=int(a[2]))
class Receptors:
 def __init__(self,h,d,seed):
  rng=np.random.default_rng(seed);self.ind=rng.integers(0,d,(h,8),dtype=np.int32);self.sign=rng.choice([-1,1],size=(h,8)).astype(np.float32);self.offset=rng.normal(0,.05,h).astype(np.float32)
 def __call__(self,feat):
  f=np.asarray(feat,np.float32);f=(f-f.mean())/max(.01,float(f.std()));r=(f[self.ind]*self.sign).sum(1)+self.offset;return np.ascontiguousarray(np.where(r>=np.quantile(r,.75),105.,0.),np.float32)
def scene(k,seed):
 rng=np.random.default_rng(seed);y,x=np.mgrid[-1:1:24j,-1:1:24j];cx,cy=rng.uniform(-.075,.075,2);scale=rng.uniform(.86,1.12);r=np.sqrt((x-cx)**2+(y-cy)**2)/scale
 if k<3:
  if k==0:p=(r<.52).astype(float)
  elif k==1:p=(np.maximum(abs(x-cx),abs(y-cy))<.43*scale).astype(float)
  else:p=((r<.61)&(r>.36)).astype(float)
  a=p+rng.normal(0,.025,p.shape);dy,dx=np.gradient(a);edge=np.sqrt(dx*dx+dy*dy);channels=[a,edge,abs(dx)-abs(dy),np.zeros_like(a),np.zeros_like(a),np.zeros_like(a)]
 else:
  vel=[-.30,.30,0][k-3];base=rng.uniform(-.17,.17);x0=rng.uniform(-.10,.10);a=np.exp(-((x-x0)**2+(y-base)**2)/.045);b=np.exp(-((x-x0)**2+(y-base-vel)**2)/.045);d=b-a+rng.normal(0,.017,a.shape);cy1=(a*y).sum()/a.sum();cy2=(b*y).sum()/b.sum();shift=cy2-cy1;energy=np.abs(d).mean();channels=[np.zeros_like(a),np.zeros_like(a),np.zeros_like(a),d,np.full_like(a,shift),np.full_like(a,max(0.,.12-energy))]
 return np.concatenate([c.ravel() for c in channels]).astype(np.float32)
def acoustic(word,seed):
 rng=np.random.default_rng(seed);p=ROOT/'audio'/f'{WORDS.index(word)}_{seed}.wav';p.parent.mkdir(exist_ok=True)
 if not p.exists():subprocess.run(['espeak','-v','ru','-s',str(int(rng.integers(125,166))),'-p',str(int(rng.integers(43,62))),'-w',str(p),word],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 sr,a=wavfile.read(p);a=a.astype(np.float32);ii=np.flatnonzero(abs(a)>max(1,abs(a).max()*.018));a=a[ii[0]:ii[-1]+1];features=[]
 for frame in np.array_split(a,16):
  spec=np.abs(np.fft.rfft(frame*np.hanning(len(frame)),n=1024));freq=np.fft.rfftfreq(1024,1/sr);edges=np.geomspace(100,5500,17);features.extend([np.log1p(np.mean(spec[(freq>=lo)&(freq<hi)])) for lo,hi in zip(edges[:-1],edges[1:])])
 return np.asarray(features,np.float32)
def similarity(a,b):
 a=a-a.mean();b=b-b.mean();den=float(np.linalg.norm(a)*np.linalg.norm(b));return float(a@b/den) if den>0 else 0.
def decode(a,templates):
 s=[similarity(a,b) for b in templates];return (int(np.argmax(s)) if max(s)>1e-8 else -1),s
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--cells',type=int,default=500000);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--rounds',type=int,default=4);ap.add_argument('--steps',type=int,default=40);ap.add_argument('--out',default='results.json');args=ap.parse_args();assert args.cells%10==0
 start=time.monotonic();b=Brain(args.cells,args.seed);vr=Receptors(b.h,3456,args.seed+1);ar=Receptors(b.h,256,args.seed+2);rng=np.random.default_rng(args.seed+3);initial=b.weights();manifest=[];print('init',args.cells,flush=True)
 def trial(k,seed,teacher=False,bridge=True):return b.trial(vr(scene(k,seed)),ar(acoustic(WORDS[k],seed+5000)) if teacher else None,bridge,args.steps)
 templates=[b.trial(audio=ar(acoustic(w,9000+k)),bridge=False,steps=args.steps)[b.h:].copy() for k,w in enumerate(WORDS)];print('audio template activity',[int((a>0).sum()) for a in templates],flush=True)
 result={'config':vars(args),'architecture':{'individual_neurons':args.cells,'compartments_per_neuron':5,'learnable_bridge_contacts':b.h*64,'fixed_recurrent_contacts':args.cells*2,'dt_ms':.125},'words':WORDS,'audio_template_active':[int((a>0).sum()) for a in templates],'stages':[],'manifest':manifest}
 def write():
  result['elapsed_s']=time.monotonic()-start;(ROOT/args.out).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 def evaluate(name,offset=20000):
  rows=[]
  for k in range(6):
   c=trial(k,offset+k);pred,sim=decode(c[b.h:],templates);rows.append({'label':WORDS[k],'prediction':WORDS[pred] if pred>=0 else None,'scores':sim,'visual_spikers':int((c[:b.h]>0).sum()),'auditory_spikers':int((c[b.h:]>0).sum()),'correct':pred==k})
  s={'stage':name,'correct':sum(r['correct'] for r in rows),'n':len(rows),'trials':rows,'physical':b.stats()};result['stages'].append(s);print(name,s['correct'],s['n'],s['physical'],flush=True);write()
 evaluate('before')
 for rnd in range(args.rounds):
  ks=list(range(3)) if rnd==0 else list(range(3,6)) if rnd==1 else list(range(6));rng.shuffle(ks)
  for k in ks:
   seed=1000+100*rnd+k;c=trial(k,seed,True,False);b.lib.learn(c,.24);manifest.append({'round':rnd,'word':WORDS[k],'scene_seed':seed,'audio_seed':seed+5000,'visual_spikes':int(c[:b.h].sum()),'auditory_spikes':int(c[b.h:].sum())})
  print('trained round',rnd,'contacts',b.stats(),flush=True);evaluate('objects' if rnd==0 else 'actions' if rnd==1 else f'interleaved_{rnd}')
 learned=b.weights();np.savez_compressed(ROOT/f'checkpoint_{args.cells}.npz',weights=learned,seed=args.seed,cells=args.cells);evaluate('independent_scenes',29000);b.restore(initial);evaluate('erased');b.restore(learned)
 result['acoustic_test']=[]
 for k in range(6):
  c=b.trial(audio=ar(acoustic(WORDS[k],31000+k)),bridge=False,steps=args.steps);p,s=decode(c[b.h:],templates);result['acoustic_test'].append({'label':WORDS[k],'prediction':WORDS[p] if p>=0 else None,'correct':p==k,'scores':s})
 result['checkpoint_sha256']=hashlib.sha256((ROOT/f'checkpoint_{args.cells}.npz').read_bytes()).hexdigest();result['physical_final']=b.stats();write();print('DONE',result['elapsed_s'],flush=True)
if __name__=='__main__':main()
