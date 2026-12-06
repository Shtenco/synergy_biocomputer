"""Exhaustive three-key revision test; comparison on the same saved starting states."""
import itertools,json
from memory import Episode,load_ready
from model import ROOT
from speak import revise
def main():
    b,_,_=load_ready();m=Episode(b);empty=m.state();rows=[]
    for mapping in itertools.permutations(range(3)):
        m.restore(empty)
        for i,v in enumerate(mapping):m.write(i,v)
        state=m.state()
        for key in range(3):
            for value in set(range(3))-{mapping[key]}:
                target=list(mapping);target[key]=value
                for mode in ('one','verify'):
                    m.restore(state);accepted=None;attempts=1
                    if mode=='one':m.write(key,value)
                    else:attempts,accepted=revise(m,key,value)
                    pred=[m.read(i)[0] for i in range(3)]
                    rows.append(dict(mapping=mapping,key=key,value=value,mode=mode,pred=pred,
                        accepted=accepted,attempts=attempts,updated=pred[key]==value,
                        retained=sum(pred[i]==target[i] for i in range(3) if i!=key)))
    summary={}
    for mode in ('one','verify'):
        group=[r for r in rows if r['mode']==mode]
        summary[mode]=dict(n=len(group),updated=sum(r['updated'] for r in group),retained=sum(r['retained'] for r in group),attempts=sum(r['attempts'] for r in group),declined=sum(r['accepted'] is False for r in group))
    (ROOT/'revisions.json').write_text(json.dumps(dict(summary=summary,trials=rows,activity=b.statistics()),indent=2)+'\n')
if __name__=='__main__':main()
