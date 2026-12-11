"""Read-only, deterministic lexical retrieval probe before/after continued native training.
The targets are derived from the ordered teaching log for scoring only. The host
stimulates one word, then observes output populations, not a contextual generator.
"""
import argparse,json,random
from collections import defaultdict
from pathlib import Path
import restore65 as r
import unify61 as u

def main(a):
 x,m=r.load(a.cp);e,d,p,active,inh,paths,*_=x
 rows=json.loads(a.log.read_text());assert len(rows)>=m['cursor']>=a.baseline
 old=defaultdict(set);new=defaultdict(set);seen=defaultdict(set)
 for i,z in enumerate(rows):
  s,t=z['source'],z['target'];new[s].add(t)
  if i<a.baseline:old[s].add(t)
  if i<m['cursor']:seen[s].add(t)
 new_sources=sorted(set(new)-set(old));expanded=sorted(s for s in old if new[s]-old[s]);rng=random.Random(681204)
 keys=rng.sample(new_sources,12)+rng.sample(expanded,6)
 p.mode(paths+active+inh);results=[]
 for s in keys:
  z=u.lexical(e,[e.ix[s]])[0];got=set(z['hits']);expect=seen[s];z.update(group='new_source' if s in new_sources else 'expanded',expected=sorted(expect),all_targets=sorted(new[s]),exact=got==expect,old_targets_retained=old[s]<=got,missing=sorted(expect-got),extra=sorted(got-expect));results.append(z)
  u.tr.dump(a.out,dict(cursor=m['cursor'],baseline=a.baseline,seed=681204,new_sources_total=len(new_sources),expanded_total=len(expanded),rows=results))
  print(s,z['group'],z['hits'],z['expected'],z['exact'],flush=True)
 print('EXACT',sum(z['exact'] for z in results),len(results),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--log',type=Path,required=True);p.add_argument('--baseline',type=int,default=919);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
