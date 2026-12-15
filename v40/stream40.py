"""Fresh 10k-cell audiovisual V31-style training stream on the restored V31 corpus.
Reduced chemistry enabled; only independent bank31 plastic. Teacher text is rendered
as eSpeak audio; answer and task label never enter the network. Not a continuation
of the historical 500k checkpoint, and not an end-to-end language test.
"""
import argparse,ctypes as ct,gzip,hashlib,io,json,os,subprocess,sys,time,wave
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'corpus')];os.environ['BIO_ENGINE']=str(ROOT/'engine/deep_v38.so')
from bench import Brain,F,D
from dataset31 import render
U=np.ctypeslib.ndpointer(dtype=np.uint64,flags='C_CONTIGUOUS')

def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def acoustic(text):
 raw=subprocess.check_output(['espeak','-v','ru','-s','140','-p','50','--stdout',text],stderr=subprocess.DEVNULL)
 with wave.open(io.BytesIO(raw)) as w:x=np.frombuffer(w.readframes(w.getnframes()),'<i2').astype(float)/32768;sr=w.getframerate()
 hit=np.flatnonzero(np.abs(x)>.015);x=x[hit[0]:hit[-1]+1] if len(hit) else x;win=512;frames=[];freq=np.fft.rfftfreq(win,1/sr);bins=np.geomspace(80,7500,17)
 for p in np.linspace(0,max(0,len(x)-win),8):
  z=x[int(p):int(p)+win];z=np.pad(z,(0,win-len(z)))*np.hanning(win);mag=abs(np.fft.rfft(z))**2;frames.append([np.log1p(mag[(freq>=lo)&(freq<hi)].sum()*20) for lo,hi in zip(bins,bins[1:])])
 q=np.asarray(frames);return (q>np.quantile(q,.56)).astype(np.float32).ravel()

def main():
 p=argparse.ArgumentParser();p.add_argument('--stop',type=int,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',type=Path);p.add_argument('--mid',type=int);a=p.parse_args();assert 0<=a.start<a.stop<=160000
 a.output.mkdir(parents=True,exist_ok=False);n=10000;seed=4040;t=time.monotonic();b=Brain(n,seed,2);l=b.lib
 for name,args,ret in [('configure36',[ct.c_int,ct.c_float],None),('configure_chem37',[ct.c_int],ct.c_int),('init31',[ct.c_float],ct.c_int),('enable31',[ct.c_int],None),('learn31',[ct.c_float],ct.c_uint64),('counts31',[U],None),('weights31',[F,ct.c_int],ct.c_int),('audit_chem38',[D,D],ct.c_int)]+[(f,[ct.c_char_p],ct.c_int) for f in ['save_state','load_state','bank31_save','bank31_load','save_chem38','load_chem38']]:
  f=getattr(l,name);f.argtypes=args;f.restype=ret
 l.configure36(2,0);assert l.configure_chem37(1)==0;assert l.init31(.001)==0;l.enable31(1);l.configure(1,1)
 corpus=ROOT/'corpus/dataset/world31_train.jsonl.gz';inputs={'corpus':sha(corpus),'binary':sha(ROOT/'engine/deep_v38.so'),'source':sha(Path(__file__))};assert inputs['corpus']=='31ebc1a5385c53abe88365dba039551f0839941126a18ae8ede13aa4c4e71e09'
 active=np.zeros(n,bool);prior=0
 if a.resume:
  m=json.loads((a.resume/'manifest.json').read_text());assert m['inputs']==inputs and m['next_index']==a.start and m['cells']==n and m['seed']==seed
  for k,h in m['files'].items():assert sha(a.resume/k)==h
  for name,file in [('load_state','base.bin'),('bank31_load','bank.bin'),('load_chem38','chem.bin')]:assert getattr(l,name)(os.fsencode(a.resume/file))==0
  active=np.load(a.resume/'active.npy',allow_pickle=False);prior=m['processed']
 else:assert a.start==0
 def counts():
  z=np.zeros(5,np.uint64);l.counts31(z);return dict(zip(['parent_slots','new_slots','total_slots','update_events','new_nonzero'],map(int,z)))
 def weights():
  z=np.empty(counts()['new_slots'],np.float32);assert l.weights31(z,0)==0;return z
 def checkpoint(path,next_index):
  path.mkdir(exist_ok=False)
  for name,file in [('save_state','base.bin'),('bank31_save','bank.bin'),('save_chem38','chem.bin')]:assert getattr(l,name)(os.fsencode(path/file))==0
  np.save(path/'active.npy',active,allow_pickle=False);c=np.empty(n*3,np.float64);z=np.empty(n//100*12,np.float64);assert l.audit_chem38(c,z)==0
  np.savez_compressed(path/'audit.npz',weights=weights(),soma=b.soma(),chemical_cells=c,chemical_zones=z)
  m=dict(inputs=inputs,cells=n,seed=seed,next_index=next_index,processed=next_index,counts=counts(),physical=b.summary(),files={f:sha(path/f) for f in ['base.bin','bank.bin','chem.bin','active.npy','audit.npz']});(path/'manifest.json').write_text(json.dumps(m,indent=2)+'\n');return m
 rng=np.random.default_rng(310032);iv=rng.integers(0,1536,n//2);ia=rng.integers(0,128,n//2);rows=[];initial=weights();local0=b.local();bridge0=b.bridge()
 with gzip.open(corpus,'rt') as f:
  for j,line in enumerate(f):
   if j<a.start:continue
   if j>=a.stop:break
   row=json.loads(line);aud=np.ascontiguousarray(acoustic(row['teacher'][:160])[ia]*30,np.float32);updates=spikes=0
   for frame in range(3):
    pix=render(row,frame,n=16).ravel();pix=np.r_[pix,1-pix];vis=np.ascontiguousarray(pix[iv]*30,np.float32);r=b.advance(vis,aud,steps=20);active|=r>0;updates+=int(l.learn31(.002));spikes+=int(r.sum())
   rows.append(dict(index=j,id=row['id'],updates=updates,spikes=spikes,cumulative_active=int(active.sum())));assert b.summary()['invalid_compartment_steps']==0
   if a.mid==j+1:checkpoint(a.output/'mid',j+1)
   if (j+1)%8==0:print('stream',j+1,counts(),flush=True)
 m=checkpoint(a.output/'final',a.stop);out=dict(scope=__doc__,start=a.start,stop=a.stop,processed=len(rows),prior=prior,rows=rows,changed_weights=int(np.count_nonzero(initial!=weights())),parent_local_exact=bool(np.array_equal(local0,b.local())),parent_bridge_exact=bool(np.array_equal(bridge0,b.bridge())),checkpoint=m,wall_s=time.monotonic()-t);(a.output/'results.json').write_text(json.dumps(out,indent=2)+'\n');print('final',len(rows),out['changed_weights'],m['counts'],out['wall_s'],flush=True)
if __name__=='__main__':main()
