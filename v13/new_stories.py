"""Evaluate every unused combination of the historical four story schemas."""
from itertools import product
from pathlib import Path
import argparse,json
import numpy as np
from pilot import Speech,score_stories
p=argparse.ArgumentParser()
p.add_argument('models',type=Path)
p.add_argument('--output',type=Path,default=Path('new_stories.json'))
a=p.parse_args()
s=Speech(a.models.resolve())
parts=json.loads((a.models/'APEX_BIO_V3/corpus.json').read_text())
all_rows=sum(parts,[])
old={first for first,_,_ in all_rows}
rows=[]
for group in range(4):
    examples=[(first[:-1].split(),end) for first,end,g in all_rows if g==group]
    pools=[sorted({words[k] for words,_ in examples}) for k in range(4)]
    assert [len(pool) for pool in pools]==[3,2,3,4]
    ending=examples[0][1]
    for tup in product(*pools):
        first=' '.join(tup)+'.'
        if first not in old:rows.append((first,ending,group))
assert len(rows)==len(set(first for first,_,_ in rows))==128
res={}
for name,w in [('V4',[0,1,0]),('V7',[0,0,1]),('mix',[0,.5,.5])]:
    s.weights=np.array(w);s.continuation.cache_clear()
    cases=score_stories(s,rows)
    res[name]=dict(exact=sum(r['output']==r['expected'] and r['eos'] for r in cases),total=len(cases),rows=cases)
a.output.write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n')
