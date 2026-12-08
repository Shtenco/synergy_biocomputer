"""Unreduced V45 engine with historical V50 mode-2 fix. Original V54 lexical
teaching protocol, resumable at complete pair boundaries. No full cognition claim.
"""
import argparse,ctypes as ct,hashlib,json,os,random,resource,sys,time,shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'engine'))
from graph27 import Graph
from long51 import corpus,detok,score,EOS,digest,sample
from long54_full import stream
os.environ['BIO_ENGINE']=str(ROOT/'engine/deep_v55.so')
FILES={'base.bin':('save_state','load_state'),'graph.bin':('save_graph37','load_graph37'),'chem.bin':('save_chem38','load_chem38'),'bank.bin':('bank31_save','bank31_load')}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def atomic(p,s):
 q=p.with_name(p.name+'.tmp')
 with q.open('w') as f:f.write(s);f.flush();os.fsync(f.fileno())
 q.replace(p)
 fd=os.open(p.parent,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
def dump(p,x):atomic(p,json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def check(rc,label):
 if rc!=0:raise RuntimeError(f'{label}: native return {rc}')
class Experiment:
 def __init__(self,seed,threads):
  self.seed=seed;self.threads=threads;self.rec,self.bank,self.meta,self.qs=corpus(seed);self.seqs=[stream(z) for z in self.rec];self.voc=sorted({w for s in self.seqs for w in s});self.ix={w:i for i,w in enumerate(self.voc)}
  self.pairs=[(di,self.ix[a],self.ix[b]) for di,s in enumerate(self.seqs) for a,b in zip(s,s[1:])];self.n=((len(self.voc)*40+99)//100)*100
  self.identity=dict(seed=seed,threads=threads,stream_sha256=digest(self.rec),engine_sha256=sha(ROOT/'engine/deep_v55.so'),source_sha256=sha(ROOT/'engine/deep_v55.cpp'),driver_sha256=sha(ROOT/'train55.py'),corpus_sha256=sha(ROOT/'corpus51.txt'),stream_driver_sha256=sha(ROOT/'long54_full.py'),corpus_driver_sha256=sha(ROOT/'long51.py'),graph_driver_sha256=sha(ROOT/'engine/graph27.py'),brain_driver_sha256=sha(ROOT/'engine/bench.py'),cells=self.n,planned_pairs=len(self.pairs))
  self.g=Graph(self.n//20,self.n,seed,threads);self.l=l=self.g.lib;U=np.ctypeslib.ndpointer(dtype=np.uint64,flags='C_CONTIGUOUS')
  for name,args,ret in [('configure36',[ct.c_int,ct.c_float],None),('configure_chem37',[ct.c_int],ct.c_int),('init31',[ct.c_float],ct.c_int),('enable31',[ct.c_int],None),('learn31',[ct.c_float],ct.c_uint64),('counts31',[U],None),('f30_capture_pre',[ct.c_int],ct.c_int),('f30_observe_post',[ct.c_int,ct.c_float],ct.c_int)]:
   f=getattr(l,name);f.argtypes=args;f.restype=ret
  for pair in FILES.values():
   for name in pair:f=getattr(l,name);f.argtypes=[ct.c_char_p];f.restype=ct.c_int
  l.configure36(2,0);check(l.configure_chem37(1),'chemistry');l.configure(1,1);check(l.init31(.001),'bank');l.enable31(1)
  ids=random.Random(seed+77).sample(range(self.g.groups),len(self.voc)*2);self.pre=ids[:len(self.voc)];self.post=ids[len(self.voc):];self.links={};self.steps=[];self.elapsed=0.;self.consolidated=False
 def link(self,u):
  if u not in self.links:self.links[u]=self.g.link([self.pre[u]],self.post,3)
  return self.links[u]
 def stimulate(self,k):
  x=self.g.current([k]);a=self.g.b.advance(x[:self.n//2],x[self.n//2:],steps=30,learn=True);self.l.learn31(.002);self.l.learn_bridge(a,.0001);return a
 def teach_one(self):
  j=len(self.steps);di,u,v=self.pairs[j];g,l=self.g,self.l;k=self.link(u);t=time.perf_counter()
  g.reset();l.f27_enable(0);sp=self.stimulate(self.pre[u]);check(l.f30_capture_pre(k),'capture pre');g.reset();rp=self.stimulate(self.post[v]);check(l.f30_observe_post(k,1.),'observe post')
  dt=time.perf_counter()-t;self.elapsed+=dt;self.steps.append(dict(index=j,document=di,source=self.voc[u],target=self.voc[v],pre_spiking=int(np.count_nonzero(sp[g.e[self.pre[u]]])),post_spiking=int(np.count_nonzero(rp[g.e[self.post[v]]])),elapsed_s=dt))
 def consolidate(self):
  t=time.perf_counter()
  for k in self.links.values():self.g.consolidate(k,12.,0.,2)
  self.elapsed+=time.perf_counter()-t;self.consolidated=True
 def report(self):
  k=len(self.steps);n=sum(sum(len(s)-1 for s in self.seqs[:i+1])<=k for i in range(len(self.seqs)));bc=np.zeros(5,np.uint64);self.l.counts31(bc)
  return dict(**self.identity,scope=__doc__,planned_documents=len(self.rec),completed_documents=n,completed_pairs=k,vocabulary=len(self.voc),compartments=8*self.n,training_s=self.elapsed,graph_links=len(self.links),graph_contacts=self.l.f27_contacts(),bank_counts=bc.tolist(),physical=self.g.b.summary(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,complete=k==len(self.pairs) and self.consolidated,consolidated=self.consolidated,missing_teacher_spikes=sum(not x['pre_spiking'] or not x['post_spiking'] for x in self.steps))
 def snapshot(self,root,keep=2):
  root.mkdir(parents=True,exist_ok=True);k=len(self.steps);label=f'pair_{k:06d}'+('_consolidated' if self.consolidated else '');final=root/label;tmp=root/(label+'.tmp');assert not final.exists() and not tmp.exists(),('existing generation',label)
  tmp.mkdir();t=time.perf_counter()
  for name,(fn,_) in FILES.items():
   check(getattr(self.l,fn)(os.fsencode(tmp/name)),fn)
   with (tmp/name).open('rb') as f:os.fsync(f.fileno())
  dump(tmp/'steps.json',self.steps);m=self.report();m.update(link_order=list(self.links),files={name:sha(tmp/name) for name in [*FILES,'steps.json']});dump(tmp/'manifest.json',m);tmp.rename(final);atomic(root/'LATEST',label+'\n');dump(root/'progress.json',m)
  print('CHECKPOINT',k,'/',len(self.pairs),'documents',m['completed_documents'],'train_s',round(self.elapsed,3),'save_s',round(time.perf_counter()-t,3),flush=True)
  if keep:
   old=sorted(p for p in root.glob('pair_*') if p.is_dir() and not p.name.endswith('.tmp') and p!=final)
   for p in (old[:-(keep-1)] if keep>1 else old):shutil.rmtree(p)
  return final
 def restore(self,root):
  label=(root/'LATEST').read_text().strip();assert label.startswith('pair_') and '/' not in label and '\\' not in label;p=root/label;m=json.loads((p/'manifest.json').read_text())
  assert all(m[k]==v for k,v in self.identity.items()),'Incompatible experiment';assert set(m['files'])==set(FILES)|{'steps.json'}
  for f,h in m['files'].items():assert sha(p/f)==h,('hash mismatch',f)
  self.steps=json.loads((p/'steps.json').read_text());assert len(self.steps)==m['completed_pairs']<=len(self.pairs)
  for j,(z,(di,u,v)) in enumerate(zip(self.steps,self.pairs)):assert (z['index'],z['document'],z['source'],z['target'])==(j,di,self.voc[u],self.voc[v])
  order=list(dict.fromkeys(u for _,u,v in self.pairs[:len(self.steps)]));assert order==m['link_order']
  for u in order:self.link(u)
  for name,(_,fn) in FILES.items():check(getattr(self.l,fn)(os.fsencode(p/name)),fn)
  self.elapsed=m['training_s'];self.consolidated=m['consolidated'];assert self.l.f27_contacts()==m['graph_contacts'];print('RESTORED',len(self.steps),'pairs',flush=True);return p
 def generate(self,root,output):
  assert len(self.steps)==len(self.pairs) and self.consolidated,'Incomplete training: no benchmark score'
  # Output is chosen only from measured spikes. Host addresses cues, not gold words.
  label=(root/'LATEST').read_text().strip();qs=[q for q in self.qs if q['known']];allowed=np.array([w not in {q['prompt'] for q in qs} for w in self.voc],bool)
  data=json.loads(output.read_text()) if output.exists() else dict(scope='Lexical bigram test; host addressing, no full cognition claim',stream_sha256=self.identity['stream_sha256'],checkpoint=label,rows=[])
  assert data['stream_sha256']==self.identity['stream_sha256'] and data['checkpoint']==label
  for q in qs[len(data['rows']):]:
   rng=np.random.default_rng(self.seed*100+q['sample']);ctx=q['prompt'];tokens=[];events=[];ended=False;start=time.perf_counter()
   for step in range(480):
    u=self.ix.get(ctx)
    if u is None or u not in self.links:break
    self.g.reset();self.l.f27_enable(1)
    for k in self.links.values():self.l.f27_link_enable(k,int(k==self.links[u]))
    x=self.g.advance([self.pre[u]],30)+self.g.advance(steps=50);c=x[self.g.e[self.post]].sum(1);w=np.where((c>=4)&allowed,c,0);j=sample(w,rng,temp=.8,top=12)
    if j is None:break
    ctx=self.voc[j];events.append({'word':ctx,'spikes':int(c[j]),'nonzero_candidates':int(np.count_nonzero(w))})
    if ctx==EOS:ended=True;break
    tokens.append(ctx)
   r=score(q,detok(tokens),ended,[],self.rec,self.bank,self.meta,time.perf_counter()-start,len(events),output_tokens=tokens,spike_events=events);data['rows'].append(r);dump(output,data);print('QUERY',q['sample'],len(r['text']),ended,flush=True)
def main():
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['train','probe','roundtrip']);a.add_argument('--seed',type=int,default=53411);a.add_argument('--threads',type=int,default=4);a.add_argument('--run',type=Path,required=True);a.add_argument('--resume',action='store_true');a.add_argument('--max-pairs',type=int,help='Absolute stop cursor');a.add_argument('--checkpoint-every',type=int,default=32);a.add_argument('--keep',type=int,default=2);a.add_argument('--output',type=Path);args=a.parse_args();assert args.checkpoint_every>0 and args.keep>=0
 e=Experiment(args.seed,args.threads)
 if args.resume or args.mode!='train':p=e.restore(args.run)
 elif (args.run/'LATEST').exists():raise RuntimeError('Existing run: use --resume')
 if args.mode=='roundtrip':
  assert args.output is not None;args.output.mkdir(parents=True,exist_ok=False)
  for name,(fn,_) in FILES.items():check(getattr(e.l,fn)(os.fsencode(args.output/name)),fn)
  m=json.loads((p/'manifest.json').read_text());report={k:sha(args.output/k)==m['files'][k] for k in FILES};dump(args.output/'roundtrip.json',report);assert all(report.values()),report;print(report,flush=True);return
 if args.mode=='probe':assert args.output is not None;e.generate(args.run,args.output);return
 limit=min(len(e.pairs),args.max_pairs if args.max_pairs is not None else len(e.pairs));assert limit>=len(e.steps);saved=len(e.steps) if args.resume else -1
 while len(e.steps)<limit:
  e.teach_one();k=len(e.steps)
  if k%8==0:print('PAIR',k,'/',len(e.pairs),round(e.elapsed,3),flush=True)
  if k%args.checkpoint_every==0 and k<len(e.pairs):e.snapshot(args.run,args.keep);saved=k
 if len(e.steps)==len(e.pairs) and not e.consolidated:e.consolidate();e.snapshot(args.run,args.keep)
 elif saved!=len(e.steps):e.snapshot(args.run,args.keep)
 print(json.dumps(e.report(),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
