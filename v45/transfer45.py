"""V10/V11 algorithmic transfer and original V32 policy. No neural claim for this module."""
import ast,collections,itertools,math,random
from pathlib import Path
p=ast.parse((Path(__file__).parent/'provenance/explore32.py').read_text())
cls=next(x for x in p.body if isinstance(x,ast.ClassDef) and x.name=='Policy')
exec(compile(ast.unparse(cls).replace('range(4)','range(3)'),'<V32 three-action policy>','exec'))
N=6; PERMS=list(itertools.permutations(range(3)))
PATHS=[p for n in range(1,5) for p in itertools.product(range(3),repeat=n)]
def world(seed,ambiguous=False):
 r=random.Random(seed)
 def cyc():
  a=r.sample(range(N),N);out=[0]*N
  for i,u in enumerate(a):out[u]=a[(i+1)%N]
  return out
 a=r.sample(range(N),N);pair=list(range(N))
 for u,v in zip(a[::2],a[1::2]):pair[u]=v;pair[v]=u
 h=r.sample(range(N),2);merge=[x if x in h else r.choice(h) for x in range(N)]
 rel=[cyc(),cyc(),cyc()] if ambiguous else [cyc(),pair,merge]
 order=r.sample(range(3),3);return [rel[i] for i in order],tuple(order.index(i) for i in range(3))
def apply(rel,path,x,perm=(0,1,2)):
 for j in path:x=rel[perm[j]][x]
 return x
def signature(rel):
 return [sum(x==i for i,x in enumerate(rel))/N,sum(rel[x]==i for i,x in enumerate(rel))/N,sum(rel[x]==x for x in rel)/N,len(set(rel))/N]
def explore(rel,seed,mode,budget=40):
 pol=Policy(seed,mode);s=0;obs=[];trace=[]
 for _ in range(budget):
  a=pol.act(s);t=rel[a][s];trace.append([s,a,t])
  if (s,a) not in pol.edges:obs.append([s,a,t])
  pol.observe(s,a,t);s=t
  if len(pol.edges)==N*3:break
 return obs,trace
def infer(source,demo,target,support,ask,budget=2):
 paths=[p for p in PATHS if all(apply(source,p,s)==y for s,y in demo)]
 if not paths:return [],[],[],None
 alignment=min(PERMS,key=lambda p:sum((a-b)**2 for k in range(3) for a,b in zip(signature(source[k]),signature(target[p[k]]))))
 hyp=[(p,m) for p in paths for m in PERMS];history=[];rem=list(support)
 def ent(x):
  counts=collections.Counter(apply(target,p,x,m) for p,m in hyp)
  return -sum(v/len(hyp)*math.log2(v/len(hyp)) for v in counts.values()) if hyp else 0
 for _ in range(budget):
  if not hyp or not rem:break
  x=max(rem,key=ent)
  if ent(x)<=1e-12:break
  y=ask(x);rem.remove(x);history.append([x,y]);hyp=[(p,m) for p,m in hyp if apply(target,p,x,m)==y]
 return paths,hyp,history,alignment
