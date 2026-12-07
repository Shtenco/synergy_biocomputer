"""Decode-only pilot: 36 trained lexical cues, exact archived checkpoints.
Physical spike events vs autoregressive word tokens; not held-out speech."""
import argparse,json,random,time
from pathlib import Path
import numpy as np
from bench43 import restore,Inner,FILES,sha
from transfer45 import N
ROOT=Path(__file__).resolve().parent

def run(folder,out):
 data=json.loads((folder/'result.json').read_text());cp=folder/'checkpoint';m=json.loads((cp/'manifest.json').read_text());assert all(sha(cp/k)==h for k,h in m['files'].items());assert m['engine']==sha(ROOT/'engine/deep_v42.so')
 g,meta=restore(ROOT/'parent42/final',ROOT/'parent42/parent4106.json');l=g.lib
 p=Inner(0,existing=g,allocation=data['v44_allocation']);used=set(sum(meta['banks'].values(),[]))|set(data['v44_allocation']);free=iter(random.Random(data['seed']+10).sample(sorted(set(range(g.groups))-used),g.groups-len(used)));wb=[next(free) for _ in range(8)];new=[]
 for w in data['worlds']:
  q=[next(free) for _ in range(N*3)];d=[next(free) for _ in range(N)];assert q==w['cue_groups'] and d==w['dest_groups'];k=g.link(q,d,3);assert k==w['link'];new.append(k)
 all_dest=sum([w['dest_groups'] for w in data['worlds']],[])
 for z in data['speech_order']:
  for d,delay,k in zip([wb[:N],[wb[6]],[wb[7]]],z['delays'],z['links']):assert g.link(all_dest,d,delay)==k;new.append(k)
 for k,(_,f) in FILES.items():assert getattr(l,f)(str(cp/k).encode())==0
 p0,w0=g.export();ref=np.load(folder/'contacts.npz');assert np.array_equal(p0,ref['contacts']) and np.array_equal(w0,ref['weights']);l.enable31(0);p.mode([])
 def say(w,s,c):
  t0=time.perf_counter();g.reset();l.f27_enable(1);on=set(data['speech_order'][c]['links']);d=data['worlds'][w]['dest_groups'][s]
  for k in new:l.f27_link_enable(k,int(k in on))
  count=np.zeros(8,int);first=[None]*8
  for t in range(5,111,5):
   r=g.advance([d] if t<=30 else [],5);count+=r[g.e[wb]].sum(1).astype(int)
   for j,v in enumerate(count):
    if v>=4 and first[j] is None:first[j]=t
  events=sorted([[t,j] for j,t in enumerate(first) if t is not None]);actual=[j for t,j in events];gold=[6,s,7] if c==0 else [s,6,7];return dict(world=w,state=s,context=c,actual=actual,expected=gold,events=events,exact=actual==gold and len(set(t for t,j in events))==len(events),execution_s=time.perf_counter()-t0)
 say(0,0,0);rows=[say(w,s,c) for c in range(2) for w in range(3) for s in range(N)];report=dict(seed=data['seed'],rows=rows,exact=sum(z['exact'] for z in rows),n=len(rows),tokens=sum(len(z['actual']) for z in rows),execution_s=sum(z['execution_s'] for z in rows),physical=g.b.summary());out.write_text(json.dumps(report,indent=2)+'\n');print(data['seed'],report['exact'],report['n'],report['tokens'],report['execution_s'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run(a.folder,a.output)
