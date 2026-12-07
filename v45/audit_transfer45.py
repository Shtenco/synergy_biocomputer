"""Algorithmic transfer control on fixed, fresh seeds. Target support/test disjoint.
No native solver here. Counts wrong and abstained separately; neither is success.
"""
import json,random,collections
from pathlib import Path
from transfer45 import N,PATHS,world,apply,infer
r=random.Random(45145);rows=[]
for k in range(200):
 raw,p=world(50000+3*k);source=[raw[j] for j in p]
 target,m=world(50001+3*k,k%2==1)
 hidden=r.choice([p for p in PATHS if len(p)==3]);demo=[(x,apply(source,hidden,x)) for x in range(N)]
 support=r.sample(range(N),N//2);test=sorted(set(range(N))-set(support))
 for budget in range(4):
  ps,hs,history,al=infer(source,demo,target,support,lambda x:apply(target,hidden,x,m),budget)
  for x in test:
   ans=apply(target,hidden,x,m);pred=set(apply(target,p,x,mp) for p,mp in hs)
   rows.append(dict(case=k,kind='ambiguous' if k%2 else 'structured',budget=budget,x=x,actual=ans,consensus=sorted(pred),status='abstain' if len(pred)!=1 else 'correct' if ans in pred else 'wrong',calibration=history,v10=apply(target,ps[0],x,al)==ans,unmapped=apply(target,ps[0],x)==ans))
summary={}
for b in range(4):
 q=[z for z in rows if z['budget']==b];summary[str(b)]=dict(collections.Counter(z['status'] for z in q),total=len(q),v10=sum(z['v10'] for z in q),unmapped=sum(z['unmapped'] for z in q))
Path('evidence/algorithmic45.json').write_text(json.dumps(dict(scope=__doc__,seed=45145,summary=summary,rows=rows),indent=2)+'\n');print(summary)
