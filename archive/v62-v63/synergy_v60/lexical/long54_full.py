"""Feasibility run on exact V45 electrochemical solver, word-level training.
All base/bridge/bank31 currents, local learning, receptor modulation and chemical
cycles enabled. F27 conditional lexical graph, one input/output assembly per
observed word. No pretrained weights, no paragraphs, no software word counts.
This is a lexical subsystem, NOT integration of all historical cognitive modules.
A limited-pair run is explicitly incomplete and has no comparable final score.
"""
import argparse,ctypes as ct,hashlib,json,os,random,time,sys,resource
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'engine'));os.environ['BIO_ENGINE']=str(ROOT/'engine/deep_v42.so')
from graph27 import Graph
from long51 import corpus,lex,SEP,EOS,digest

def stream(z):
 seq=[z['prompt']]
 for i,p in enumerate(z['text'].split('\n\n')):
  if i:seq.append(SEP)
  seq.extend(lex(p))
 return seq+[EOS]

def run(seed,out,limit):
 rec,_,_,_=corpus(seed);seqs=[stream(z) for z in rec];voc=sorted(set(sum(seqs,[])));ix={v:i for i,v in enumerate(voc)};pairs=sum(len(s)-1 for s in seqs);n=((len(voc)*40+99)//100)*100
 t=time.perf_counter();g=Graph(n//20,n,seed,4);l=g.lib
 U=np.ctypeslib.ndpointer(dtype=np.uint64,flags='C_CONTIGUOUS')
 for name,args,ret in [('configure36',[ct.c_int,ct.c_float],None),('configure_chem37',[ct.c_int],ct.c_int),('init31',[ct.c_float],ct.c_int),('enable31',[ct.c_int],None),('learn31',[ct.c_float],ct.c_uint64),('counts31',[U],None),('f30_capture_pre',[ct.c_int],ct.c_int),('f30_observe_post',[ct.c_int,ct.c_float],ct.c_int)]:
  f=getattr(l,name);f.argtypes=args;f.restype=ret
 l.configure36(2,0);assert l.configure_chem37(1)==0;l.configure(1,1);assert l.init31(.001)==0;l.enable31(1)
 ids=random.Random(seed+77).sample(range(g.groups),len(voc)*2);pre=ids[:len(voc)];post=ids[len(voc):];links={};steps=[];completed=0;start=time.perf_counter();bc=np.zeros(5,np.uint64)
 def emit():
  l.counts31(bc);r=dict(scope=__doc__,seed=seed,stream_sha256=digest(rec),planned_documents=len(rec),completed_documents=completed,planned_pairs=pairs,completed_pairs=len(steps),vocabulary=len(voc),cells=n,compartments=n*8,engine_sha256=hashlib.sha256((ROOT/'engine/deep_v42.so').read_bytes()).hexdigest(),training_s=time.perf_counter()-start,steps=steps,bank_counts=bc.tolist(),physical=g.b.summary(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,complete=completed==len(rec));out.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
 def stimulate(k):
  x=g.current([k]);a=g.b.advance(x[:n//2],x[n//2:],steps=30,learn=True);l.learn31(.002);l.learn_bridge(a,.0001);return a
 for di,s in enumerate(seqs):
  for a,b in zip(s,s[1:]):
   if limit is not None and len(steps)>=limit:emit();return
   ti=time.perf_counter();u,v=ix[a],ix[b]
   if u not in links:links[u]=g.link([pre[u]],post,3)
   k=links[u];g.reset();l.f27_enable(0);sp=stimulate(pre[u]);assert l.f30_capture_pre(k)==0;g.reset();rp=stimulate(post[v]);assert l.f30_observe_post(k,1.)==0
   steps.append(dict(document=di,source=a,target=b,pre_spiking=int(np.count_nonzero(sp[g.e[pre[u]]])),post_spiking=int(np.count_nonzero(rp[g.e[post[v]]])),elapsed_s=time.perf_counter()-ti));emit();print('pair',len(steps),a,b,steps[-1]['elapsed_s'],flush=True)
  completed+=1;emit()
 for k in links.values():g.consolidate(k,12.,0.,2)
 emit()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,default=53411);a.add_argument('--limit-pairs',type=int);a.add_argument('--out',type=Path,required=True);q=a.parse_args();run(q.seed,q.out,q.limit_pairs)
