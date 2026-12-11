"""Read-only population burst scorer. Count every spike bin, partition per
population on an inactivity gap >2ms, and accept clusters of >=4 spikes total.
No text deduplication: two separated clusters of one word are two outputs.
Sort by threshold-crossing time and record simultaneous outputs.
"""
import argparse,json
from pathlib import Path

def score(row,targets,gap=20,threshold=4):
 bursts=[]
 for j,t in enumerate(targets):
  chunks=[]
  for step,counts,*_ in row['trace']:
   n=counts[j]
   if not n:continue
   if not chunks or step-chunks[-1][-1][0]>gap:chunks.append([])
   chunks[-1].append((step,n))
  for c in chunks:
   count=sum(n for _,n in c)
   if count<threshold:continue
   s=0;cross=None
   for step,n in c:
    s+=n
    if s>=threshold:cross=step;break
   bursts.append(dict(word=t,group=j,onset_ms=c[0][0]/10,end_ms=c[-1][0]/10,threshold_ms=cross/10,spikes=count))
 bursts.sort(key=lambda x:(x['threshold_ms'],x['group']));words=[x['word'] for x in bursts];ties=sum(a['threshold_ms']==b['threshold_ms'] for a,b in zip(bursts,bursts[1:]));return dict(prompt=row['prompt'],expected=row['expected'],words=words,exact=words==row['expected'] and ties==0,ties=ties,bursts=bursts,legacy_bin_words=row['generated'],observed_ms=row['observed_ms'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();m=json.loads(a.manifest.read_text());ts=[t for _,_,t in m['context69_triples']];r={str(f):[score(row,ts) for row in json.loads(f.read_text())['rows']] for f in a.inputs};a.out.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n');
 for f,rows in r.items():
  for z in rows:print(f,z['words'],z['exact'],'ties',z['ties'])
