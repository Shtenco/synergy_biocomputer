"""Experimental internal speech from physically planned action and predicted outcome.
V34 solver, engineered state/action/word ensembles and context gates. Training uses
observed transitions and paired spike windows. At recall only current state and
planning goal are stimulated; the host does not select an action or outcome.
Word ordering is scored from onset times, no sentence template used to fill words.
"""
import argparse,ctypes as ct,json,random,time,os
from pathlib import Path
from collections import deque
import numpy as np
from reflect34 import Reflect

WORDS=['пойду','налево','направо','ожидаю','ключ','выход','дверь','коридор','мост']
class Inner(Reflect):
 def __init__(self,seed,gain=3.,veto=24.,rival=24.,existing=None,allocation=None):
  super().__init__(5,2,seed,reserve=34,existing=existing,allocation=allocation);self.word_gain=gain;self.veto_gain=veto;self.rival_gain=rival
  p=self.extra_start
  def bank(n):
   nonlocal p
   a=np.array(self.extra_allocation[(p-self.extra_start)//5:(p-self.extra_start)//5+n],dtype=np.int32) if self.extra_allocation is not None else np.arange(p,p+n*5,5,dtype=np.int32);p+=5*n;return a
  self.current=bank(5);self.selected=bank(10).reshape(5,2);self.word=bank(len(WORDS));self.delaybank=bank(5);self.goalcue=bank(5)
  assert p==self.groups
  self.gate=[];self.select=[];self.rehearse=[];self.wordpaths=[];self.compete=[];self.goalstop=[];self.known={}
  def new(src,dst,kind,delay=3):
   l=self.g.link(list(src),list(dst),delay);self.links.append(l);kind.append(l);return l
  def pair(s,d,kind,w,ex=1,delay=1):
   l=new([s],[d],kind,delay);assert self.lib.fixed34(l,int(s),int(d),w,ex,delay)==0;return l
  def learn(s,d,kind,delay=3):
   l=new([s],[d],kind,delay);self.g.teach([s,d],[l]);self.g.consolidate(l,gain,0.,1);return l
  # State-context veto: suppress selectors belonging to all other current states.
  for s in range(5):
   l=new([self.current[s]],self.selected.ravel(),self.gate,1)
   for u in range(5):
    if u!=s:
     for j in self.selected[u]:assert self.lib.fixed34(l,int(self.current[s]),int(j),veto,0,1)==0
  for s in range(5):
   for a in range(2):
    j=self.selected[s,a]
    learn(self.motor[s,a],j,self.select,3+12*a)
    learn(j,self.hip[s,a],self.rehearse,3)
    # Speech is activated from measured physical activity, not a host-selected answer.
    learn(j,self.word[0],self.wordpaths,1)
    learn(j,self.word[1+a],self.wordpaths,14)
    learn(j,self.word[3],self.wordpaths,23)
    if rival>0:
     l=new([j],[j,self.selected[s,1-a]],self.compete,1)
     assert self.lib.relay29(int(j),l,.4)==0
     assert self.lib.fixed34(l,int(j),int(self.selected[s,1-a]),rival,0,1)==0
  # Early asymmetric inhibition for equal-time choices. The shorter route
  # arrives a whole propagation hop earlier; no host comparison of answers.
  for s in range(5):
   m=int(self.motor[s,0]);j=int(self.selected[s,1]);l=new([m],[j],self.compete,1)
   assert self.lib.relay29(m,l,.4)==0
   assert self.lib.fixed34(l,m,j,36.,0,1)==0
  # Explicit target input is separate from the recurrent state wave. The
  # goal's own inhibitory cells continuously veto both local action selectors.
  for s in range(5):
   l=new([self.goalcue[s]],self.selected[s],self.goalstop,1)
   for j in self.selected[s]:assert self.lib.fixed34(l,int(self.goalcue[s]),int(j),36.,0,1)==0
  for t in range(5):
   learn(self.pred[t],self.delaybank[t],self.wordpaths,18)
   learn(self.delaybank[t],self.word[4+t],self.wordpaths,12)
 def observe(self,s,a,t):
  r=self.detect(s,a,t);self.known[s,a]=t
  return r
 def speak(self,s,goal,cut='none',steps=190,reset=True):
  if reset:self.g.reset()
  paths=self.bm+self.select+self.gate+self.goalstop+self.compete+self.rehearse+self.fwd+self.wordpaths
  if cut=='plan':paths=[l for l in paths if l not in self.bm]
  if cut=='prediction':paths=[l for l in paths if l not in self.fwd]
  if cut=='context':paths=[l for l in paths if l not in self.gate]
  if cut=='speech':paths=[l for l in paths if l not in self.wordpaths]
  self.mode(paths);self.lib.f27_enable(1)
  banks=[self.selected.ravel(),self.pred,self.word];counts=[np.zeros(len(x),int) for x in banks];first=[[None]*len(x) for x in banks]
  for step in range(5,steps+1,5):
   cue=([int(self.state[goal])] if step<=int(os.getenv("BIO_GOAL_STEPS","30")) else [])+([int(self.current[s])] if step<=95 else [])+[int(self.goalcue[goal])]
   r=self.g.advance(cue,5)
   for k,b in enumerate(banks):
    counts[k]+=self.counts(r,b)
    for i,v in enumerate(counts[k]):
     if v>=4 and first[k][i] is None:first[k][i]=step
  # Decode only actual threshold crossings in onset order; same-time ties are
  # marked as ambiguous, not repaired or reordered by language software.
  seen=sorted((t,i) for i,t in enumerate(first[2]) if t is not None)
  return {'selected':np.flatnonzero(counts[0]>=4).tolist(),'predicted':np.flatnonzero(counts[1]>=4).tolist(),'tokens':[WORDS[i] for t,i in seen],'token_ids':[i for t,i in seen],'times':[t for t,i in seen],'selector_first':first[0],'prediction_first':first[1],'counts':[x.tolist() for x in counts],'text':' '.join(WORDS[i] for t,i in seen)}

def oracle(edges,s,goal):
 d={goal:0};q=deque([goal])
 while q:
  t=q.popleft()
  for (u,a),v in edges.items():
   if v==t and u not in d:d[u]=d[t]+1;q.append(u)
 return [a for (u,a),v in edges.items() if u==s and s!=goal and s in d and d.get(v,999)==d[s]-1]

def run(seed,output,quick,gain,veto,rival):
 start=time.monotonic();p=Inner(seed,gain,veto,rival);rng=random.Random(seed);old=p.g.b.local();br=p.g.b.bridge();edges={}
 # Directed chain + shortcuts. No optimal paths are shown during learning.
 order=list(range(5));rng.shuffle(order)
 for i,s in enumerate(order[:-1]):
  a=rng.randrange(2);edges[s,a]=order[i+1]
  if i+2<len(order):edges[s,1-a]=order[i+2]
 for (s,a),t in edges.items():
  z=p.observe(s,a,t);assert z['updated']==1,(s,a,t,z)
 pairs=[(s,g) for s in range(5) for g in range(5) if len(oracle(edges,s,g))==1];rng.shuffle(pairs)
 if quick:pairs=pairs[:4]
 rows=[]
 def probe(s,g,cut='none',name='initial'):
  a=oracle(edges,s,g);gold=[0,1+a[0],3,4+edges[s,a[0]]] if len(a)==1 else []
  z=p.speak(s,g,cut);z.update(name=name,s=s,goal=g,cut=cut,expected=gold,optimal=a,correct=z['token_ids']==gold and len(set(z['times']))==len(z['times']) and z['selected']==[2*s+a[0]] and z['predicted']==[edges[s,a[0]]] if gold else not z['tokens']);rows.append(z);print(name,s,g,cut,z['selected'],z['predicted'],z['token_ids'],z['times'],'gold',gold,z['correct'],flush=True)
 for s,g in pairs:probe(s,g)
 for cut in ('plan','prediction','context','speech'):
  for s,g in pairs[:1 if quick else 3]:probe(s,g,cut)
 # Revise a transition by showing a contradicting observation (no error label).
 s,a=next(iter(edges));t=edges[s,a];alt=order[-1] if t!=order[-1] else order[-2]
 # Only revise if the new target differs and cannot be the source.
 before=p.g.export();rev=p.observe(s,a,alt);edges[s,a]=alt
 for q,g in [(u,v) for u in range(5) for v in range(5) if len(oracle(edges,u,v))==1 and u==s][:3]:probe(q,g,name='revised')
 pp,w=p.g.export();np.savez_compressed(output.with_suffix('.npz'),contacts=pp,weights=w,cells=p.g.n,seed=seed,groups=p.groups,states=p.state,motors=p.motor,selected=p.selected,word=p.word,current=p.current,pred=p.pred)
 out={'scope':__doc__,'seed':seed,'cells':p.g.n,'params':[gain,veto,rival],'contacts':len(w),'rows':rows,'revision':rev,'parent_exact':bool(np.array_equal(old,p.g.b.local()) and np.array_equal(br,p.g.b.bridge())),'physical':p.g.b.summary(),'elapsed_s':time.monotonic()-start};output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print('SUMMARY',sum(x['correct'] for x in rows if x['cut']=='none' and x['name']=='initial'),len(pairs),'revision',rev,'time',out['elapsed_s'],flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=3500);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--quick',action='store_true');ap.add_argument('--gain',type=float,default=3.);ap.add_argument('--veto',type=float,default=24.);ap.add_argument('--rival',type=float,default=24.);a=ap.parse_args();run(a.seed,a.output,a.quick,a.gain,a.veto,a.rival)
