from pathlib import Path
import argparse,json,sys
import numpy as np
from pilot import Speech,speak,ENDINGS
from verified_write import recall,revise
p=argparse.ArgumentParser();p.add_argument('models',type=Path);p.add_argument('physical',type=Path)
p.add_argument('--output',type=Path,default=Path('revision_results.json'))
p.add_argument('--seeds',type=int,nargs='+',default=[308,309,310])
a=p.parse_args()
speech=Speech(a.models.resolve());speech.weights=np.array(json.loads(Path(__file__).with_name('pilot_results.json').read_text())['language']['weights_HH_V4_V7'])
sys.path.insert(0,str(a.physical.resolve()/'APEX_BIO_V9'))
from checkpoint import build,step
from overwrite import make_cases
rows=[]
for seed in a.seeds:
    net,mask=build(seed)
    for i,(mapping,k,new,order) in enumerate(make_cases(200000+seed,6)):
        original=np.zeros(len(mask))
        for key in order:
            original,r=step(net,mask,original,key,mapping[key]);assert r['finite'] and not r['invalid']
        base,r=step(net,mask,original,k,new);assert r['finite'] and not r['invalid']
        checked,attempts,accepted=revise(net,mask,original,k,new)
        wanted=list(mapping);wanted[k]=new
        for mode,st in [('single',base),('verified',checked)]:
            results=[]
            for j in range(3):
                pred=recall(net,mask,st,j)
                phrase=speak(speech,pred)
                results.append(dict(key=j,expected=int(wanted[j]),prediction=pred,changed=j==k,
                                    success=phrase['eos'] and phrase['ending']==ENDINGS[wanted[j]],**phrase))
            rows.append(dict(seed=seed,episode=i,mode=mode,attempts=1 if mode=='single' else attempts,
                             accepted=accepted if mode=='verified' else None,results=results))
summary={}
for mode in ('single','verified'):
    sel=[r for r in rows if r['mode']==mode]
    queries=[t for r in sel for t in r['results']]
    summary[mode]=dict(episodes=len(sel),updated=sum(t['changed'] and t['success'] for t in queries),
                       retained=sum(not t['changed'] and t['success'] for t in queries),
                       attempts=sum(r['attempts'] for r in sel),rejected=sum(r['accepted'] is False for r in sel))
a.output.write_text(json.dumps(dict(summary=summary,rows=rows),ensure_ascii=False,indent=2)+'\n')
