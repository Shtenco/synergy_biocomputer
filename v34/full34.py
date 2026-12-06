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
 corpus=ROOT/'dataset'/'world31_train.jsonl.gz';binary=ROOT.parent/'apex_bio_v31_followup'/'engine'/'deep.so'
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
 # Diagnostic branch from the checkpoint; retain the original capacity layout.
 out['loaded_checkpoint']={'cursor':prior,'files':meta['files'],'physical':c.b.summary(),'counts':counts()}
 bank=np.empty(counts()['new_slots'],np.float32);assert g.lib.weights31(bank,0)==0;bank_digest=hashlib.sha256(bank.tobytes()).hexdigest();del bank
 assert all(exact().values());p0,w0=g.export();assert np.array_equal(p0,contacts) and np.array_equal(w0,weights)
 z34=np.load(Path(__file__).resolve().parent/'independent3401.npz',allow_pickle=False)
 shift=60000;link_shift=int(p0[:,2].max())+1;pp=z34['contacts'].copy();pp[:,:2]+=shift;pp[:,2]+=link_shift;ww=z34['weights'];group_shift=(shift-a.offset)//20
 h=Graph(group_shift+int(z34['groups']),n,42,a.threads,offset=a.offset,existing=c.b)
 p_all=np.ascontiguousarray(np.concatenate([p0,pp]));w_all=np.ascontiguousarray(np.concatenate([w0,ww]));assert h.lib.graph29_import(len(w_all),p_all.ravel(),w_all)==0
 gotp,gotw=h.export();assert np.array_equal(gotp,p_all) and np.array_equal(gotw,w_all)
 out['import']={'previous_contacts':len(w0),'new_contacts':len(ww),'total_contacts':len(w_all),'preserved_exact':True,'total_synaptic_slots':counts()['total_slots']+len(ww),'offset':shift,'link_shift':link_shift};print('import',out['import'],flush=True);write()
 st=z34['states']+group_shift;mot=z34['motor']+group_shift;pred=z34['pred']+group_shift
 fwd=(z34['forward']+link_shift).tolist();back=(z34['backward']+link_shift).tolist();gids=int(p_all[:,2].max())+1
 def mode(ls):
  for i in range(gids):h.lib.f27_link_enable(i,int(i in ls))
  h.lib.f27_enable(1)
 def plan(s,goal,cut=False,reset=True,steps=55):
  if reset:h.reset()
  mode([] if cut else back);seen=np.zeros(mot.shape[1],int)
  for t in range(5,steps+1,5):
   r=h.advance([st[goal]] if t<=30 else [],5);seen+=r[h.e[mot[s]]].sum(1).astype(int);a=np.flatnonzero(seen>=4).tolist()
   if a:return a,t
  return [],None
 def prediction(s,a):
  h.reset();mode(fwd);r=h.advance([mot[s,a]],30)+h.advance(steps=60);return np.flatnonzero(r[h.e[pred]].sum(1)>=4).tolist()
 h.lib.enable31(0);h.lib.configure(0,1)
 for kind,s,goal,gold,cut,reset,steps in [('plan_live',0,2,[1],False,False,35),('plan',0,4,[1],False,True,70),('plan_cut',0,2,[],True,True,35)]:
  ans,lat=plan(s,goal,cut,reset,steps);out['rows'].append({'kind':kind,'start':s,'goal':goal,'expected':gold,'prediction':ans,'latency_steps':lat,'correct':ans==gold});print(out['rows'][-1],flush=True);write()
 ans=prediction(0,1);out['rows'].append({'kind':'prediction','expected':[2],'prediction':ans,'correct':ans==[2]});print(out['rows'][-1],flush=True);write()
 h.lib.f27_enable(0);c.lib.multi_enable(1);c.lib.configure(1,1);c.setlinks();c.reset();gold=[0]
 for m in z24['mappings']:gold.append(int(m[gold[-1]]))
 r=c.b.advance(c.pulse([(0,0)],partial=24,seed=242000),steps=25)+c.b.advance(steps=130);pr=[winner(x) for x in c.counts(r)];out['legacy']={'expected':gold,'prediction':pr,'correct':gold==pr};print('legacy',out['legacy'],flush=True)
 gotp,gotw=h.export();bank=np.empty(counts()['new_slots'],np.float32);assert h.lib.weights31(bank,0)==0;out['final_exact']={'base_and_chain23':c.parent_exact(),'v24':bool(np.array_equal(w24,c.weights())),'v25':bool(all(np.array_equal(x,y) for x,y in zip(k.state(),s25))),'v26':bool(all(np.array_equal(x,y) for x,y in zip(l.state(),[z['w'],z['d']]))),'combined_graph':bool(np.array_equal(gotp,p_all) and np.array_equal(gotw,w_all)),'restored_bank':hashlib.sha256(bank.tobytes()).hexdigest()==bank_digest};out['snapshot_not_modified']=all(sha(a.resume/f)==v for f,v in meta['files'].items());write();assert all(out['final_exact'].values());assert out['snapshot_not_modified'];print('FINAL',out['final_exact'],flush=True)
if __name__=='__main__':main()
