"""Audit actual sample support and remove overlap with the earlier pilot test."""
import argparse,gzip,json,collections
from pathlib import Path
import numpy as np
from dataset20 import SHAPES

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--pilot',type=Path,default=Path('pilot.json'));p.add_argument('--result',type=Path,default=Path('independent25.json'));p.add_argument('--output',type=Path,default=Path('audit25.json'));a=p.parse_args()
 old=json.loads(a.pilot.read_text());j=json.loads(a.result.read_text());ids=j['ids']['test'];wanted=set(ids);gt={};all_counts=collections.Counter()
 with gzip.open(a.data/'world20_test.jsonl.gz','rt') as f:
  for line in f:
   r=json.loads(line);k=r['shapes'][1];all_counts[k]+=1
   if r['id'] in wanted:gt[r['id']]=k
 assert len(gt)==len(ids)==len(wanted);y=np.array([gt[i] for i in ids]);keep=np.array([i not in set(old['ids']['test']) for i in ids]);support=np.bincount(y,minlength=len(SHAPES));r={'requested_test':j['config']['test'],'actual_test':len(ids),'actual_pilot_test':len(old['ids']['test']),'test_overlap_with_pilot':len(ids)-int(keep.sum()),'strict_test':int(keep.sum()),'shape_support':dict(zip(SHAPES,map(int,support))),'all_test_corpus_support':{name:all_counts[k] for k,name in enumerate(SHAPES)},'strict_scores':{}}
 for cond,v in j['runs'].items():
  r['strict_scores'][cond]={}
  for name,z in v.items():
   if isinstance(z,dict):
    pred=np.asarray(z['pred']);assert len(pred)==len(y) and z['n']==len(y) and z['correct']==int((pred==y).sum());r['strict_scores'][cond][name]={'correct':int(((pred==y)&keep).sum()),'n':int(keep.sum())}
 pred=np.asarray(j['raw_centroid']['pred']);r['strict_raw_centroid']={'correct':int(((pred==y)&keep).sum()),'n':int(keep.sum())};a.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n');print(json.dumps(r,ensure_ascii=False))
if __name__=='__main__':main()
