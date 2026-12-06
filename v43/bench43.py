"""Restore V42 joint state, graft original V35 physical planner. State labels are
engineered. The environment supplies local observed transitions only, never an
optimal path. No symbolic search in inference. Independent scoring afterward.
"""
import argparse, ctypes as ct, json, os, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'legacy')]
os.environ['BIO_ENGINE']=str(ROOT/'engine/deep_v42.so')
from graph27 import Graph
from bench import F
from inner35 import Inner
from unified41 import scene,retina,SUB,SEX,ROOTS,ENDS,ACC,NOM,MECH,OUT
from integrated42 import PAIRS,FILES,sha,U

def restore(parent,report):
 meta=json.loads(report.read_text());n=meta['cells'];seed=meta['seed'];banks=meta['banks'];g=Graph(n//20,n,seed,2);l=g.lib
 for k,s,d in PAIRS:
  assert g.link(sum([banks[x] for x in s.split('+')],[]),sum([banks[x] for x in d.split('+')],[]),3)==meta['links'][k]
 for name,args,ret in [('init31',[ct.c_float],ct.c_int),('enable31',[ct.c_int],None),('counts31',[U],None),('weights31',[F,ct.c_int],ct.c_int)]+[(f,[ct.c_char_p],ct.c_int) for pair in FILES.values() for f in pair]:
  q=getattr(l,name);q.argtypes=args;q.restype=ret
 m=json.loads((parent/'manifest.json').read_text());assert m['engine']==sha(ROOT/'engine/deep_v42.so')
 for k,(_,f) in FILES.items():
  if k=='bank.bin':assert l.init31(.001)==0
  assert sha(parent/k)==m['files'][k];rc=getattr(l,f)(os.fsencode(parent/k));assert rc==0,(k,rc)
 return g,meta

def bank_weights(g):
 z=np.zeros(5,np.uint64);g.lib.counts31(z);w=np.empty(z[1],np.float32);assert g.lib.weights31(w,0)==0;return w

def visual(g,banks,case):
 p,a,o,fs=case;x=np.zeros(g.n,np.float32)
 for k,v in zip(banks['retina_person']+banks['retina_object']+banks['retina_motion'],retina(scene(*case))):x[g.e[k]]=v;x[g.i[k]]=v
 g.reset();g.lib.f27_enable(1);s=g.b.advance(x[:g.n//2],x[g.n//2:],steps=30)+g.advance(steps=160);c=s[g.e].sum(1)
 def pick(k,lab):
  v=[z for b,z in zip(banks[k],lab) if c[b]>=4];return v[0] if len(v)==1 else None
 q=[pick(k,v) for k,v in [('actor_word',SUB),('verb_stem',ROOTS),('suffix',ENDS),('object_acc',ACC),('object_nom',NOM),('result_word',OUT)]]
 gold=f'{SUB[p]} {ROOTS[a]}{ENDS[SEX[p]]} {ACC[o]}. {NOM[o]} {OUT[a^MECH[o]]}.';actual=f'{q[0]} {q[1]}{q[2]} {q[3]}. {q[4]} {q[5]}.' if None not in q else None
 return dict(case=case,expected=gold,actual=actual,exact=actual==gold)

def run(args):
 t=time.monotonic();world=json.loads(args.world.read_text());g,meta=restore(args.parent,args.report);banks=meta['banks'];l=g.lib
 oldp,oldw=g.export();bank0=bank_weights(g);nold=len(meta['links']);used=set(sum(banks.values(),[]));allocation=[k for k in range(0,g.groups,5) if k not in used][:69];assert len(allocation)==69
 p=Inner(world['seed'],existing=g,allocation=allocation)
 rows=[];observations=[];retention=[]
 def save():
  pp,w=g.export();mask=pp[:,2]<nold;result=dict(scope=__doc__,world=world['name'],world_sha256=sha(args.world),allocation=allocation,observations=observations,rows=rows,retention=retention,old_graph_exact=bool(np.array_equal(oldp,pp[mask]) and np.array_equal(oldw,w[mask])),old_bank_exact=bool(np.array_equal(bank0,bank_weights(g))),contacts=len(w),physical=g.b.summary(),elapsed_s=time.monotonic()-t);args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 for s,a,d in world['observations']:
  z=p.observe(s,a,d);observations.append(dict(s=s,a=a,outcome=d,**z))
 print('trained',world['name'],len(observations),flush=True);save()
 def probe(q,cut='none',stage='test'):
  s,goal=q;z=p.speak(s,goal,cut=cut);rows.append(dict(stage=stage,query=q,cut=cut,**z));save();print(stage,cut,q,z['selected'],z['predicted'],z['text'],flush=True)
 for q in world['queries']:probe(q)
 for cut in ['plan','prediction','context','speech']:probe(world['queries'][0],cut,'ablation')
 p.mode([])
 for q in [r['case'] for r in meta['rows'] if r['mode']=='visual'][:4]:retention.append(visual(g,banks,q));save()
 if world.get('revision'):
  s,a,d=world['revision'];z=p.observe(s,a,d);observations.append(dict(s=s,a=a,outcome=d,revision=True,**z));save()
  for q in world['revision_queries']:probe(q,stage='revision')
 if args.checkpoint:
  args.checkpoint.mkdir(exist_ok=False)
  for k,(f,_) in FILES.items():assert getattr(l,f)(os.fsencode(args.checkpoint/k))==0,k
  (args.checkpoint/'manifest.json').write_text(json.dumps({'files':{k:sha(args.checkpoint/k) for k in FILES},'world_sha256':sha(args.world),'allocation':allocation,'engine':sha(ROOT/'engine/deep_v42.so'),'cells':g.n,'seed':meta['seed']},indent=2)+'\n')
 save()
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--world',type=Path,required=True);ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--checkpoint',type=Path);run(ap.parse_args())
