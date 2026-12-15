"""Independent-process continuation test of structural state, including RNG.
Native checkpoint ABI, trusted files only. No active V23/V24 circuits here.
"""
import argparse,ctypes as ct,hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
from concept25 import Concept
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(mode,folder):
 c=Concept(2000,76,1 if mode=='prepare' else 2,48,64,.18);lib=c.lib
 for name in ('save_state','load_state','concept_save','concept_load'):
  f=getattr(lib,name);f.argtypes=[ct.c_char_p];f.restype=ct.c_int
 def snap(prefix,load=False):
  a=folder/(prefix+'.base');b=folder/(prefix+'.concept');assert getattr(lib,'load_state' if load else 'save_state')(str(a).encode())==0;assert getattr(lib,'concept_load' if load else 'concept_save')(str(b).encode())==0
 rng=np.random.default_rng(251234);features=[]
 for _ in range(14):
  x=(rng.random(256)>.5).astype(np.float32);features.append(np.r_[x,1-x].astype(np.float32))
 if mode=='prepare':
  for f in features[:6]:c.trial(f,learn=True,disable=True,novelty=.94,rest=0)
  lib.reset_probe();lib.concept_reset_fast();lib.concept_enable(1);v=np.zeros(c.b.h,np.float32);v[c.src]=features[6]*30;c.b.advance(v,steps=19);snap('mid')
 else:snap('mid',True)
 # Finish the cue and allow delayed synaptic events to propagate; no reset at reload.
 spikes=c.b.advance(steps=41)
 # Further learning tests preservation of random choices and structural topology.
 for f in features[7:]:c.trial(f,learn=True,disable=True,novelty=.94,rest=0)
 snap(mode);r={'base_sha256':sha(folder/(mode+'.base')),'concept_sha256':sha(folder/(mode+'.concept')),'spike_sha256':hashlib.sha256(spikes.tobytes()).hexdigest(),'stats':c.stats(),'physical':c.b.summary()};(folder/(mode+'.json')).write_text(json.dumps(r,indent=2)+'\n');print(mode,r['stats'],r['base_sha256'],r['concept_sha256'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['test','prepare','resume']);p.add_argument('--folder',type=Path,default=ROOT/'state25_check');a=p.parse_args();a.folder.mkdir(exist_ok=True)
 if a.mode!='test':run(a.mode,a.folder)
 else:
  for m in ('prepare','resume'):subprocess.run([sys.executable,str(Path(__file__).resolve()),m,'--folder',str(a.folder)],check=True)
  x=json.loads((a.folder/'prepare.json').read_text());y=json.loads((a.folder/'resume.json').read_text());r={'scope':'2,000 cells, independent processes 1 vs 2 threads; resume mid physical recall, then continue structural learning. V23/V24 inactive. Native ABI.','exact':{k:x[k]==y[k] for k in x},'prepare':x,'resume':y};(ROOT/'state25_results.json').write_text(json.dumps(r,indent=2)+'\n');print(r['exact']);assert all(r['exact'].values())
