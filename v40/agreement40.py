"""V27-inspired factorized agreement and action-object learning on V38.
Training teaches subject->gender, gender->past suffix, action->root and action->object separately.
No full sentence or subject/action pair occurs in training. Input is two engineered concept cues.
Readout uses explicit role order and stem+suffix concatenation; not discovered grammar.
"""
import argparse,ctypes as ct,json,os,random,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'engine'));os.environ['BIO_ENGINE']=str(ROOT/'engine/deep_v38.so')
from graph27 import Graph
SUBJECTS=['мальчик','девочка','брат','сестра','учитель','учительница']
GENDERS=[0,1,0,1,0,1]
ROOTS=['чита','рисова','откры','закры'];OBJECTS=['книгу','картину','дверь'];OBJ=[0,1,2,2];SUFFIX=['л','ла']

def run(seed,output):
 t=time.monotonic();r=random.Random(seed);g=Graph(500,10000,seed,1);l=g.lib
 for name,args in [('configure36',[ct.c_int,ct.c_float]),('configure_chem37',[ct.c_int]),('f30_capture_pre',[ct.c_int]),('f30_observe_post',[ct.c_int,ct.c_float])]:
  f=getattr(l,name);f.argtypes=args;f.restype=None if name=='configure36' else ct.c_int
 l.configure36(2,0);assert l.configure_chem37(1)==0
 ids=iter(r.sample(range(g.groups),len(SUBJECTS)*2+len(ROOTS)*2+len(OBJECTS)+4))
 def bank(n):return [next(ids) for _ in range(n)]
 subject=bank(len(SUBJECTS));actor=bank(len(SUBJECTS));gender=bank(2);action=bank(len(ROOTS));root=bank(len(ROOTS));ending=bank(2);obj=bank(len(OBJECTS))
 edges=[(subject,actor,list(zip(subject,actor))),(subject,gender,[(s,gender[k]) for s,k in zip(subject,GENDERS)]),(gender,ending,list(zip(gender,ending))),(action,root,list(zip(action,root))),(action,obj,[(a,obj[k]) for a,k in zip(action,OBJ)])]
 links=[g.link(s,d,3) for s,d,_ in edges];obs=[(k,s,d) for k,(_,_,pairs) in zip(links,edges) for s,d in pairs];r.shuffle(obs)
 for k,s,d in obs:
  g.reset();l.f27_enable(0);g.advance([s],30);assert l.f30_capture_pre(k)==0;g.reset();g.advance([d],30);assert l.f30_observe_post(k,1.)==0
 for k in links:g.consolidate(k,3.,0.,1)
 p,w=g.export();rows=[]
 def pick(counts,bank,labels):
  a=[s for s,z in zip(labels,bank) if counts[z]>=4];return a[0] if len(a)==1 else None
 cases=[(i,j) for i in range(len(subject)) for j in range(len(action))];r.shuffle(cases)
 def probe(i,j,mode):
  disabled=[] if mode=='intact' else [links[1]] if mode=='gender_cut' else [links[4]] if mode=='object_cut' else []
  c=g.probe([subject[i],action[j]],rest=110,disabled=disabled)
  a,b,s,o=[pick(c,bank,labels) for bank,labels in [(actor,SUBJECTS),(root,ROOTS),(ending,SUFFIX),(obj,OBJECTS)]]
  expected=f'{SUBJECTS[i]} {ROOTS[j]}{SUFFIX[GENDERS[i]]} {OBJECTS[OBJ[j]]}.';actual=f'{a} {b}{s} {o}.' if None not in (a,b,s,o) else None
  rows.append(dict(subject=i,action=j,mode=mode,expected=expected,actual=actual,readout=[a,b,s,o],exact=actual==expected,actor_spikes=c[actor].tolist(),stem_spikes=c[root].tolist(),suffix_spikes=c[ending].tolist(),object_spikes=c[obj].tolist()));print(seed,mode,expected,'|',actual,flush=True)
 def save():
  result=dict(scope=__doc__,seed=seed,cells=g.n,training_episodes=len(obs),contacts=len(w),rows=rows,physical=g.b.summary(),wall_s=time.monotonic()-t);result['scores']={m:[sum(x['exact'] for x in rows if x['mode']==m),sum(x['mode']==m for x in rows)] for m in sorted({x['mode'] for x in rows})};output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 for i,j in cases:probe(i,j,'intact')
 save()
 for mode in ['gender_cut','object_cut','restored']:
  for i,j in cases[:4]:probe(i,j,mode)
  save()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.seed,a.output)
