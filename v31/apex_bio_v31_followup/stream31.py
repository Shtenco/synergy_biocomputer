"""V31 continuous audiovisual training of independent bank, expanded graph frozen
V27/V23/V24/V25/V26 reloaded and checked exactly. Frozen cognitive probes, not
full-corpus training. New graph is relocated to an unused microzone range.
"""
import argparse,ctypes as ct,json,time,sys,hashlib,gzip,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent / "apex_bio_v31"
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'apex_bio_v27'))
sys.path.insert(0,str(Path(__file__).resolve().parent/"engine"))
from multi24 import Circuit,winner
from concept25 import Concept
from run26 import Hier,config
from graph27 import Graph,unique,I,F
from causal31 import NAMES,ACC,GEN,GENDER,ACTORS,VERBS,PREDICATES,PROPERTIES

def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--parent-v26',type=Path,default=ROOT/'parent_v26');p.add_argument('--graph',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--threads',type=int,default=4);p.add_argument('--offset',type=int,default=20000);p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,required=True);p.add_argument('--resume',type=Path);a=p.parse_args();assert 0<=a.start<a.stop<=160000;start=time.monotonic();d=a.parent_v26;d25=d/'parent_v25';d24=d25/'parent_v24';n=500000
 c=Circuit(n,42,11,4,32,[(i,i+1) for i in range(10)],parent=a.base,legacy=d24/'parent_chain23.npz',threads=a.threads)
 z24=np.load(d24/'weights24_500k.npz',allow_pickle=False);w24=np.ascontiguousarray(z24['weights']);assert np.array_equal(c.ids,z24['indices']);c.lib.multi_weights(w24,1);c.lib.multi_enable(0);c.lib.chain_configure(0)
 k=Concept(n,42,a.threads,fan=48,targets=512,gain=.18,sources=4096,existing=c.b);z25=np.load(d25/'concept25_500k.npz',allow_pickle=False);s25=tuple(np.ascontiguousarray(z25[q]) for q in ['pre','weights','uses']);k.restore(s25);k.lib.concept_enable(0)
 l=Hier(n,42,a.threads,existing=c.b);z=np.load(d/'lex26_500k.npz',allow_pickle=False);params=z['params'].tolist();params[-1]=int(params[-1]);fast=z['fast'].tolist();fast[-1]=int(fast[-1]);st=np.load(d/'lex26_trainstats.npz',allow_pickle=False);l.lib.lex_stats.argtypes=[F,ct.c_int];l.lib.lex_stats.restype=ct.c_int;assert l.lib.lex_stats(np.ascontiguousarray(st['stats']),1)==0;config(l,params,fast);l.load(np.ascontiguousarray(z['w']),np.ascontiguousarray(z['d']));l.lib.lex_enable(0,0,0)
 with np.load(a.graph,allow_pickle=False) as q:contacts=np.ascontiguousarray(q['contacts']);weights=np.ascontiguousarray(q['weights']);labels=q['labels'].tolist();source_seed=int(q['seed'])
 rep=json.loads(a.report.read_text());assert rep['seed']==source_seed and rep['labels']==labels and rep['contacts']==len(weights)
 g=Graph(5*len(labels),n,42,a.threads,offset=a.offset,existing=c.b);contacts[:,:2]+=a.offset
 g.lib.graph29_import.argtypes=[ct.c_int,I,F];g.lib.graph29_import.restype=ct.c_int;assert g.lib.graph29_import(len(weights),contacts.ravel(),weights)==0
 def exact():
  pp,ww=g.export();return {'base_v27_and_chain23':c.parent_exact(),'v24':bool(np.array_equal(w24,c.weights())),'v25':bool(all(np.array_equal(x,y) for x,y in zip(k.state(),s25))),'v26':bool(all(np.array_equal(x,y) for x,y in zip(l.state(),[z['w'],z['d']]))),'v31_graph':bool(np.array_equal(pp,contacts) and np.array_equal(ww,weights))}
 out={'scope':__doc__,'cells':n,'graph_source_seed':source_seed,'offset':a.offset,'contacts':len(weights),'initial_exact':exact(),'rows':[]};assert all(out['initial_exact'].values())
 def write():out.update(elapsed_s=time.monotonic()-start,physical=c.b.summary());a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 write();print('initial',out['initial_exact'],flush=True)
 # Allocate a second independent physical bank after every parent extension exists.
 U=np.ctypeslib.ndpointer(dtype=np.uint64,flags='C_CONTIGUOUS')
 for name,args,ret in [('init31',[ct.c_float],ct.c_int),('enable31',[ct.c_int],None),('counts31',[U],None),('learn31',[ct.c_float],ct.c_uint64),('weights31',[F,ct.c_int],ct.c_int)]:
  fn=getattr(g.lib,name);fn.argtypes=args;fn.restype=ret
 assert g.lib.init31(.001)==0
 def counts():
  a=np.zeros(5,np.uint64);g.lib.counts31(a);return dict(zip(['parent_slots','new_slots','total_slots','update_events','new_nonzero'],map(int,a)))
 out['capacity_before']=counts();assert out['capacity_before']['new_slots']==out['capacity_before']['parent_slots'];write();print('allocated',out['capacity_before'],flush=True)
 # Migrate the independently trained V31 bank by destination and local slot.
 # Deterministic topology generation depends on (i,j), not packed index.
 with np.load(ROOT/'results'/'new_capacity31_500k.npz',allow_pickle=False) as saved:
  old=np.ascontiguousarray(saved['weights']);oldn=int(saved['parent_slots']);assert int(saved['cells'])==n and int(saved['seed'])==42 and len(old)==oldn
 newn=counts()['new_slots'];new=np.full(newn,.001,np.float32)
 def layout(size):
  e=size-(n*16+(n//2)*64);q,r=divmod(e,n);fans=np.full(n,16+q,np.int64);fans[n//2:]+=64;fans[:r]+=1;return fans,np.r_[0,np.cumsum(fans)],r
 of,oldstarts,orr=layout(oldn);nf,ns,nrr=layout(newn);assert np.all(nf>=of)
 bounds=sorted(set([0,orr,nrr,n//2,n]));copied=0
 for lo,hi in zip(bounds,bounds[1:]):
  if hi==lo:continue
  a0=int(of[lo]);a1=int(nf[lo]);assert np.all(of[lo:hi]==a0) and np.all(nf[lo:hi]==a1)
  new[ns[lo]:ns[hi]].reshape(hi-lo,a1)[:,:a0]=old[oldstarts[lo]:oldstarts[hi]].reshape(hi-lo,a0);copied+=(hi-lo)*a0
 assert copied==oldn and g.lib.weights31(new,1)==0
 check=np.empty_like(new);assert g.lib.weights31(check,0)==0 and np.array_equal(check,new)
 out['bank_migration']={'copied':copied,'new_slots':newn-oldn,'values_exact':True,'topology_basis':'deterministic post/local-slot mapping'};del old,check,new,of,oldstarts,nf,ns;write();print('bank migration',out['bank_migration'],flush=True)
 g.lib.enable31(0)
 # Train new bank only. The causal and speech extensions are loaded and frozen,
 # but gated off during sensory learning, not an end-to-end language run.
 from dataset31 import render
 from dataset26 import acoustic
 def sha(path):
  with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
 for name in ('save_state','load_state','bank31_save','bank31_load'):
  f=getattr(g.lib,name);f.argtypes=[ct.c_char_p];f.restype=ct.c_int
 corpus=ROOT/'dataset'/'world31_train.jsonl.gz';binary=Path(__file__).resolve().parent/'engine'/'deep.so'
 inputs={k:sha(v) for k,v in [('corpus',corpus),('binary',binary),('graph',a.graph),('report',a.report),('base',a.base),('legacy_capacity',ROOT/'results'/'new_capacity31_500k.npz')]};inputs.update({str(x.relative_to(d)):sha(x) for x in sorted(d.rglob('*.npz'))})
 ck=a.output.parent/'checkpoint';ck.mkdir(exist_ok=True,parents=True)
 if (ck/'manifest.json').exists():raise ValueError('choose a fresh output directory to avoid overwriting a committed checkpoint')
 active=np.zeros(n,bool);prior=0
 if a.resume:
  meta=json.loads((a.resume/'manifest.json').read_text());assert meta['inputs']==inputs and meta['next_index']==a.start
  for pth,h in meta['files'].items():assert sha(a.resume/pth)==h
  assert g.lib.load_state(os.fsencode(a.resume/'base.bin'))==0;assert g.lib.bank31_load(os.fsencode(a.resume/'bank.bin'))==0
  active=np.load(a.resume/'active.npy',allow_pickle=False);prior=meta['processed']
 elif a.start!=0:raise ValueError('initial stream starts at index zero; use a checkpoint to resume')
 # Fixed balanced random receptive fields; no labels or answer fed to learning.
 rng=np.random.default_rng(310032);ixv=rng.integers(0,1536,n//2);ixa=rng.integers(0,128,n//2)
 g.lib.f27_enable(0);g.lib.enable31(1);g.lib.configure(1,1);out['stream']=[];out['stream_scope']='60 steps (6 ms) per record, visual features from three rendered frames, auditory features from actual eSpeak waveforms; no resets; only bank31 plastic; not proof of linguistic learning.'
 with gzip.open(corpus,'rt') as fp:
  for j,line in enumerate(fp):
   if j<a.start:continue
   if j>=a.stop:break
   tic=time.monotonic();row=json.loads(line);aa=np.ascontiguousarray(acoustic(row['teacher'][:160],140,50)[ixa]*30,np.float32);events=0;spikes=0
   for frame in range(3):
    pix=render(row,frame,n=16).ravel();pix=np.r_[pix,1-pix];vv=np.ascontiguousarray(pix[ixv]*30,np.float32)
    r=c.b.advance(vv,aa,steps=20);active|=r>0;events+=int(g.lib.learn31(.002));spikes+=int(r.sum())
   rec={'index':j,'id':row['id'],'updates':events,'spikes':spikes,'cumulative_active':int(active.sum()),'wall_s':time.monotonic()-tic};out['stream'].append(rec);write();print('stream',rec,flush=True);assert c.b.summary()['invalid_compartment_steps']==0
 assert len(out['stream'])==a.stop-a.start and all(exact().values());out['final_exact']=exact();out['capacity_after']=counts();out['estimate_seconds_for_160k']=160000*sum(x['wall_s'] for x in out['stream'])/len(out['stream']);write()
 # Store exact dynamic base/bank state at an episode boundary. All other graphs
 # are inactive and reconstructed from hash-verified frozen input weights.
 for fname,fn in [('base.bin',g.lib.save_state),('bank.bin',g.lib.bank31_save)]:
  tmp=ck/(fname+'.tmp');assert fn(os.fsencode(tmp))==0;os.replace(tmp,ck/fname)
 np.save(ck/'active.npy',active,allow_pickle=False)
 m={'inputs':inputs,'next_index':a.stop,'processed':prior+len(out['stream']),'scope':out['stream_scope'],'files':{f:sha(ck/f) for f in ['base.bin','bank.bin','active.npy']},'physical':c.b.summary(),'counts':counts(),'wall_s':time.monotonic()-start};(ck/'manifest.tmp').write_text(json.dumps(m,indent=2)+'\n');os.replace(ck/'manifest.tmp',ck/'manifest.json');out['checkpoint']=m;write();print('checkpoint',m,flush=True)
if __name__=='__main__':main()
