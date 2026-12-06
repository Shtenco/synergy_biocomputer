"""Learn adjacent concepts and separate concept-to-word associations in V38.
Only cue stimulated at test. Tokens sorted by first spike threshold crossing.
Fixed sensory labels and window learning, not free Russian language.
"""
import argparse,ctypes as ct,json,os,random,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'engine'));os.environ['BIO_ENGINE']=str(ROOT/'engine/deep_v38.so')
from graph27 import Graph
WORDS='вода лёд тепло пар облако дождь река море'.split()
def run(seed,cells,output):
 r=random.Random(seed);start=time.monotonic();g=Graph(cells//20,cells,seed,1);l=g.lib
 for name,args in [('configure36',[ct.c_int,ct.c_float]),('configure_chem37',[ct.c_int]),('f30_capture_pre',[ct.c_int]),('f30_observe_post',[ct.c_int,ct.c_float])]:
  f=getattr(l,name);f.argtypes=args;f.restype=None if name=='configure36' else ct.c_int
 l.configure36(2,0);assert l.configure_chem37(1)==0
 groups=r.sample(range(g.groups),16);nodes=groups[:8];words=groups[8:];perm=nodes.copy();r.shuffle(perm)
 chains=[perm[:3],perm[3:]];edges=[(u,v) for c in chains for u,v in zip(c,c[1:])]
 lex=words.copy();r.shuffle(lex);mapping=dict(zip(nodes,lex));names=dict(zip(words,WORDS))
 rel=g.link(nodes,nodes,3);speech=g.link(nodes,words,3)
 observations=[(rel,u,v) for u,v in edges]+[(speech,u,v) for u,v in mapping.items()];r.shuffle(observations)
 for link,u,v in observations:
  g.reset();l.f27_enable(0);g.advance([u],30);assert l.f30_capture_pre(link)==0
  g.reset();g.advance([v],30);assert l.f30_observe_post(link,1.)==0
 for link in [rel,speech]:g.consolidate(link,3.,0.,1)
 p,w=g.export();index={int(c):k for k in groups for c in g.e[k]}
 for link,expected in [(rel,edges),(speech,list(mapping.items()))]:
  actual={(index[int(x[1])],index[int(x[0])]) for x in p if x[2]==link and x[4]==1};assert actual==set(expected)
 rows=[]
 def probe(u,mode):
  g.reset();l.f27_enable(1);l.f27_link_enable(rel,int(mode!='relation_cut'));l.f27_link_enable(speech,int(mode!='lexical_cut'))
  counts=np.zeros(len(words),int);onsets=[None]*len(words)
  for t in range(5,201,5):
   s=g.advance([u] if t<=30 else [],5);counts+=s[g.e[words]].sum(1).astype(int)
   for j,x in enumerate(counts):
    if x>=4 and onsets[j] is None:onsets[j]=t
  actual=[names[words[j]] for j in sorted((j for j,x in enumerate(onsets) if x is not None),key=lambda j:onsets[j])]
  ts=[x for x in onsets if x is not None];c=next(c for c in chains if u in c);gold=[names[mapping[v]] for v in c[c.index(u):]]
  row=dict(mode=mode,cue=u,expected=gold,actual=actual,onsets_steps=onsets,counts=counts.tolist(),ties=len(set(ts))!=len(ts),exact=actual==gold and len(set(ts))==len(ts));rows.append(row);print(seed,mode,u,row['exact'],' '.join(gold),'|',' '.join(actual),flush=True)
 order=nodes.copy();r.shuffle(order)
 for u in order:probe(u,'intact')
 for mode in ['relation_cut','lexical_cut','restored']:
  for c in chains:probe(c[0],mode)
 result=dict(seed=seed,cells=cells,training_episodes=len(observations),trained_edges=edges,mapping=mapping,words=names,chains=chains,contacts=len(w),rows=rows,physical=g.b.summary(),elapsed_s=time.monotonic()-start)
 result['scores']={m:[sum(x['exact'] for x in rows if x['mode']==m),sum(x['mode']==m for x in rows)] for m in ['intact','relation_cut','lexical_cut','restored']};output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(result['scores'],flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);ap.add_argument('--cells',type=int,default=10000);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();run(a.seed,a.cells,a.output)
