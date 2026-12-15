"""Fresh process restore of all four V45 native components. Recreate only layout
(and parent's static planner wiring), not V45 transition or speech training.
Same ABI, trusted files. Replay a deterministic continuation and held-out outputs.
"""
import argparse,ctypes as ct,json,random,tempfile
from pathlib import Path
import numpy as np
from bench43 import restore,bank_weights,Inner,FILES,sha
from bench import D
from transfer45 import N
ROOT=Path(__file__).resolve().parent

def main(run):
 data=json.loads((run/'result.json').read_text());cp=run/'checkpoint';m=json.loads((cp/'manifest.json').read_text());assert all(sha(cp/k)==h for k,h in m['files'].items());assert m['engine']==sha(ROOT/'engine/deep_v42.so')
 g,meta=restore(ROOT/'parent42/final',ROOT/'parent42/parent4106.json');l=g.lib
 p=Inner(0,existing=g,allocation=data['v44_allocation']);used=set(sum(meta['banks'].values(),[]))|set(data['v44_allocation']);free=iter(random.Random(data['seed']+10).sample(sorted(set(range(g.groups))-used),g.groups-len(used)));wb=[next(free) for _ in range(8)];new=[]
 for w in data['worlds']:
  q=[next(free) for _ in range(N*3)];d=[next(free) for _ in range(N)];assert q==w['cue_groups'] and d==w['dest_groups'];k=g.link(q,d,3);assert k==w['link'];new.append(k)
 all_dest=sum([w['dest_groups'] for w in data['worlds']],[])
 for z in data['speech_order']:
  for d,delay,k in zip([wb[:N],[wb[6]],[wb[7]]],z['delays'],z['links']):assert g.link(all_dest,d,delay)==k;new.append(k)
 def load():
  for k,(_,f) in FILES.items():
   rc=getattr(l,f)(str(cp/k).encode());assert rc==0,(k,rc)
 load();p0,w0=g.export();ref=np.load(run/'contacts.npz');contacts_exact=np.array_equal(p0,ref['contacts']) and np.array_equal(w0,ref['weights']);assert contacts_exact
 # Round-trip directly after restore. Never overwrite original files.
 with tempfile.TemporaryDirectory() as td:
  for k,(f,_) in FILES.items():assert getattr(l,f)(str(Path(td)/k).encode())==0
  hashes={k:sha(Path(td)/k)==m['files'][k] for k in FILES}
 l.audit_chem38.argtypes=[D,D];l.audit_chem38.restype=ct.c_int
 def continuation():
  r=g.advance(steps=20);c=np.empty(g.n*3,np.float64);z=np.empty(g.n//100*12,np.float64);assert l.audit_chem38(c,z)==0;return r,g.b.soma(),c,z,bank_weights(g)
 a=continuation();load();b=continuation();same=[bool(np.array_equal(x,y)) for x,y in zip(a,b)];assert all(same)
 # Replay held-out output on both learned word orders, without re-learning.
 rows=[];chosen=[]
 for ctx in [0,1]:
  chosen.append(next(z for z in data['transfer'] if z['exact'] and z['context']==ctx))
 for row in chosen:
  w=data['worlds'][row['world']];state=row['x'];events=[];tr=[];q=w['cue_groups'];d=w['dest_groups'];l.enable31(0);p.mode([])
  for i,action in enumerate(row['program']):
   final=i==len(row['program'])-1;g.reset();on={w['link']}| (set(data['speech_order'][row['context']]['links']) if final else set())
   for k in new:l.f27_link_enable(k,int(k in on))
   c=np.zeros(N,int);wc=np.zeros(8,int);first=[None]*8
   for t in range(5,(110 if final else 70)+1,5):
    r=g.advance([q[state*3+action]] if t<=30 else [],5);c+=r[g.e[d]].sum(1).astype(int)
    if final:
     wc+=r[g.e[wb]].sum(1).astype(int)
     for j,v in enumerate(wc):
      if v>=4 and first[j] is None:first[j]=t
   hits=np.flatnonzero(c>=4).tolist();state=hits[0] if len(hits)==1 else None;tr.append(state)
   if state is None:break
   if final:events=sorted([[t,j] for j,t in enumerate(first) if t is not None])
  rows.append(dict(context=row['context'],result=state,events=events,expected=row['physical'],expected_events=row['events'],exact=state==row['physical'] and events==row['events']))
 report=dict(scope=__doc__,contacts_exact=bool(contacts_exact),files_exact=hashes,continuation_arrays=dict(zip(['spikes','soma','chem_cells','chem_zones','bank'],same)),replay=rows);(run/'replay.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('run',type=Path);main(a.parse_args().run)
