"""Resume the original V41 graph and add the historical V31 plastic bank.
This is a retention/continuation experiment, not proof of new semantic learning.
All native checkpoints must be trusted, ABI-compatible and hash verified.
"""
import argparse, ctypes as ct, gzip, itertools, json, os, sys, hashlib
from pathlib import Path
import numpy as np
from unified41 import scene, retina, SUB, SEX, ROOTS, ENDS, ACC, NOM, MECH, OUT
from stream40 import acoustic, render, sha
from bench import F, D
from graph27 import Graph
ROOT=Path(__file__).resolve().parent
os.environ['BIO_ENGINE']=str(ROOT/'engine/deep_v42.so')
U=np.ctypeslib.ndpointer(dtype=np.uint64,flags='C_CONTIGUOUS')
PAIRS=[('p_sens','retina_person','hip_person'),('o_sens','retina_object','hip_object'),('a_sens','retina_motion','hip_action'),('p_mem','hip_person','person'),('o_mem','hip_object','object'),('a_mem','hip_action','action'),('actor','person','actor_word'),('gender','person','gender'),('suffix','gender','suffix'),('acc','object','object_acc'),('nom','object','object_nom'),('mech','object','mechanism'),('verb','action','verb_stem'),('cause_word','cause_binding','result_word'),('cause','action+mechanism','cause_binding'),('episode','episode_cue','hip_person+hip_object+hip_action')]
FILES={'base.bin':('save_state','load_state'),'graph.bin':('save_graph37','load_graph37'),'chem.bin':('save_chem38','load_chem38'),'bank.bin':('bank31_save','bank31_load')}
def main():
 p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--episodes',type=int,default=4);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 assert sha(a.corpus)=='31ebc1a5385c53abe88365dba039551f0839941126a18ae8ede13aa4c4e71e09'
 meta=json.loads(a.report.read_text());n=meta['cells'];seed=meta['seed'];banks=meta['banks'];g=Graph(n//20,n,seed,2);l=g.lib
 for k,s,d in PAIRS:
  assert g.link(sum([banks[x] for x in s.split('+')],[]),sum([banks[x] for x in d.split('+')],[]),3)==meta['links'][k]
 for name,args,ret in [('init31',[ct.c_float],ct.c_int),('enable31',[ct.c_int],None),('learn31',[ct.c_float],ct.c_uint64),('counts31',[U],None),('weights31',[F,ct.c_int],ct.c_int),('audit_chem38',[D,D],ct.c_int)]+[(f,[ct.c_char_p],ct.c_int) for pair in FILES.values() for f in pair]:
  q=getattr(l,name);q.argtypes=args;q.restype=ret
 def load(folder):
  m=json.loads((folder/'manifest.json').read_text());assert all(sha(folder/k)==h for k,h in m['files'].items())
  for k in ['base.bin','graph.bin','chem.bin']+(['bank.bin'] if 'bank.bin' in m['files'] else []):
   rc=getattr(l,FILES[k][1])(os.fsencode(folder/k));assert rc==0,(k,rc)
 def save(folder):
  folder.mkdir();
  for k,(s,_) in FILES.items():assert getattr(l,s)(os.fsencode(folder/k))==0,k
  m=dict(files={k:sha(folder/k) for k in FILES},cells=n,seed=seed,engine=sha(ROOT/'engine/deep_v42.so'),simulated_ms=g.b.summary()['simulated_ms']);(folder/'manifest.json').write_text(json.dumps(m,indent=2)+'\n');return m
 def counts():
  z=np.zeros(5,np.uint64);l.counts31(z);return z.tolist()
 def weights():
  z=np.empty(counts()[1],np.float32);assert l.weights31(z,0)==0;return z
 def snapshot():
  pp,w=g.export();c=np.empty(n*3,np.float64);z=np.empty(n//100*12,np.float64);assert l.audit_chem38(c,z)==0
  return dict(contacts=pp,graph_weights=w,bank_weights=weights(),soma=g.b.soma(),chemical_cells=c,chemical_zones=z,counts=np.array(counts(),np.uint64))
 def probe(case):
  p,act,o,fs=case;x=np.zeros(n,np.float32)
  for b,v in zip(banks['retina_person']+banks['retina_object']+banks['retina_motion'],retina(scene(*case))):x[g.e[b]]=v;x[g.i[b]]=v
  g.advance(steps=1500);s=g.b.advance(x[:n//2],x[n//2:],steps=30)+g.advance(steps=160);c=s[g.e].sum(1)
  def pick(b,labels):
   xs=[v for k,v in zip(banks[b],labels) if c[k]>=4];return xs[0] if len(xs)==1 else None
  q=[pick(b,lab) for b,lab in [('actor_word',SUB),('verb_stem',ROOTS),('suffix',ENDS),('object_acc',ACC),('object_nom',NOM),('result_word',OUT)]]
  gold=f'{SUB[p]} {ROOTS[act]}{ENDS[SEX[p]]} {ACC[o]}. {NOM[o]} {OUT[act^MECH[o]]}.';actual=f'{q[0]} {q[1]}{q[2]} {q[3]}. {q[4]} {q[5]}.' if None not in q else None
  return dict(case=case,expected=gold,actual=actual,exact=actual==gold,spikes=int(s.sum()))
 load(a.parent);old=g.export();assert l.init31(.001)==0;l.enable31(1);l.f27_enable(1);l.configure(1,1);initial=weights();start=save(a.output/'initial')
 rng=np.random.default_rng(310032);iv=rng.integers(0,1536,n//2);ia=rng.integers(0,128,n//2)
 with gzip.open(a.corpus,'rt') as f:records=list(map(json.loads,itertools.islice(f,a.episodes+2)))
 def train(rows):
  log=[]
  for row in rows:
   aud=np.ascontiguousarray(acoustic(row['teacher'][:160])[ia]*30,np.float32);updates=spikes=0
   for frame in range(3):
    pix=render(row,frame,n=16).ravel();pix=np.r_[pix,1-pix];v=np.ascontiguousarray(pix[iv]*30,np.float32);r=g.b.advance(v,aud,steps=20);updates+=int(l.learn31(.002));spikes+=int(r.sum())
   log.append(dict(id=row['id'],updates=updates,spikes=spikes))
  return log
 cases=[r['case'] for r in meta['rows'] if r['mode']=='visual'][:2]
 before=[probe(c) for c in cases];load(a.output/'initial');trained=train(records[:a.episodes]);mid=save(a.output/'mid');first=train(records[a.episodes:]);snap1=snapshot();final=save(a.output/'final');after=[probe(c) for c in cases]
 load(a.output/'mid');second=train(records[a.episodes:]);snap2=snapshot();replayed=save(a.output/'replayed');again=[probe(c) for c in cases]
 result=dict(scope=__doc__,seed=seed,cells=n,source_checkpoint=str(a.parent),episodes=a.episodes+2,train=trained+first,before=before,after=after,replayed_after=again,graph_unchanged=bool(np.array_equal(old[0],snap1['contacts']) and np.array_equal(old[1],snap1['graph_weights'])),changed_bank_weights=int(np.count_nonzero(initial!=snap1['bank_weights'])),arrays={k:bool(np.array_equal(snap1[k],snap2[k])) for k in snap1},file_matches={k:final['files'][k]==replayed['files'][k] for k in FILES},log_match=first==second,physical=g.b.summary(),bank_counts=counts())
 (a.output/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
