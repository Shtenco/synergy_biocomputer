"""V34 physical forward/backward recall and surprise-triggered adaptation.
Environment provides a state/action cue and observed state in two windows. It
never supplies whether prediction was wrong or the transition to retire.
Engineered groups, comparator and window boundaries; no general inference claim.
"""
import argparse, ctypes as ct, json, random, sys, time, os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'engine'))
from graph27 import Graph,I

class Reflect:
 def __init__(self,n,na,seed,igain=24.,egain=3.,wait=60,reserve=0,existing=None,allocation=None):
  self.n=n; self.na=na; self.wait=wait; self.gain=3.; self.delay=3
  p=0
  def bank(k):
   nonlocal p
   a=np.array(allocation[p:p+k],dtype=np.int32) if allocation is not None else np.arange(p,p+k,dtype=np.int32)*5;p+=k;return a
  self.state=bank(n);self.motor=bank(n*na).reshape(n,na);self.hip=bank(n*na).reshape(n,na);self.pred=bank(n);self.actual=bank(n);self.error=bank(n)
  cells=int(os.getenv("BIO_CELLS",str(max(2000,(((p+reserve)*100+199)//200)*200))));self.g=existing if existing is not None else Graph(cells//20,cells,seed,int(os.getenv("BIO_THREADS","4")));self.lib=self.g.lib
  if existing is None:
   self.lib.configure36.argtypes=[ct.c_int,ct.c_float];self.lib.configure36.restype=None;self.lib.configure36(int(os.getenv("BIO_HETERO","1")),float(os.getenv("BIO_GABA_MS","0")))
   self.lib.configure_chem37.argtypes=[ct.c_int];self.lib.configure_chem37.restype=ct.c_int;assert self.lib.configure_chem37(1)==0
  for name,args,ret in [('fixed34',[ct.c_int]*3+[ct.c_float,ct.c_int,ct.c_int],ct.c_int),('register34',[ct.c_int,I,I,I,I],ct.c_int),('motor34',[ct.c_int]*4,ct.c_int),('capture34',[],None),('adapt34',[ct.c_float,ct.c_int],ct.c_int),('relay29',[ct.c_int,ct.c_int,ct.c_float],ct.c_int)]:
   f=getattr(self.lib,name);f.argtypes=args;f.restype=ret
  self.groups=(p+reserve)*5;self.extra_start=p*5;self.extra_allocation=allocation[p:p+reserve] if allocation is not None else None;self.links=[];self.fm=[];self.bm=[];self.cmp=[]
  def link(src,dst):
   k=self.g.link(list(src),list(dst),3);self.links.append(k);return k
  def fixed(l,s,d,w,ex,delay=1):assert self.lib.fixed34(l,int(s),int(d),w,ex,delay)==0
  self.relay=link(self.pred,self.pred);self.veto=link(self.pred,self.error);self.drive=link(self.actual,self.error)
  for a,b,c in zip(self.pred,self.actual,self.error):
   assert self.lib.relay29(int(a),self.relay,.4)==0;fixed(self.veto,a,c,igain,0);fixed(self.drive,b,c,egain,1,3)
  self.cmp=[self.relay,self.veto,self.drive]
  assert self.lib.register34(n,self.actual,self.pred,self.state,self.error)==0
  self.fwd=[];self.rev=[]
  for s in range(n):
   for a in range(na):
    m=self.motor[s,a];h=self.hip[s,a];f=link([m],[h]);b=link([m],[self.state[s]]);fp=link([h],self.pred);rp=link(self.state,[m]);self.g.teach([m,h,self.state[s]],[f,b]);self.g.consolidate(f,3.,0.,1);self.g.consolidate(b,3.,0.,1)
    self.fm+=[f,fp];self.bm+=[b,rp];self.fwd.append(fp);self.rev.append(rp);assert self.lib.motor34(int(m),int(h),fp,rp)==0
  self.mode(self.fm+self.cmp)
 def mode(self,ls):
  ls=set(ls)
  for l in self.links:self.lib.f27_link_enable(l,int(l in ls))
  self.lib.f27_enable(1)
 def counts(self,r,groups):return r[self.g.e[groups]].sum(-1).astype(int)
 def detect(self,s,a,t,learn=True,cut=False):
  self.g.reset();self.mode(self.fm+self.cmp if not cut else self.fm+[self.relay,self.veto]);m=self.motor[s,a]
  r=self.g.advance([m],30);self.lib.capture34();r+=self.g.advance(steps=self.wait)
  p=self.counts(r,self.pred);r2=self.g.advance([self.actual[t]],40);e=self.counts(r2,self.error);obs=self.counts(r2,self.actual)
  updated=self.lib.adapt34(self.gain,self.delay) if learn else 0
  return {'pred':np.flatnonzero(p>=4).tolist(),'error':np.flatnonzero(e>=4).tolist(),'observed':np.flatnonzero(obs>=4).tolist(),'updated':int(updated),'pred_spikes':p.tolist(),'error_spikes':e.tolist()}
 def predict(self,s,a):
  self.g.reset();self.mode(self.fm);r=self.g.advance([self.motor[s,a]],30)+self.g.advance(steps=100);return np.flatnonzero(self.counts(r,self.pred)>=4).tolist()
 def plan(self,s,goal,cut=False):
  self.g.reset();self.mode(self.bm if not cut else []);count=np.zeros(self.na,int)
  for t in range(5,361,5):
   r=self.g.advance([self.state[goal]] if t<=30 else [],5);count+=self.counts(r,self.motor[s]);a=np.flatnonzero(count>=4).tolist()
   if a:return a,t
  return [],None

def run(seed,output,igain,egain,wait,pilot=False):
 from collections import Counter,deque
 n=5;na=2;r=random.Random(seed);p=Reflect(n,na,seed,igain,egain,wait);edges={};rows=[];start=time.monotonic()
 def check(s,a,t,expect,learn=True,cut=False):
  z=p.detect(s,a,t,learn,cut);z.update(s=s,a=a,t=t,expected_surprise=expect,cut=cut,correct=(z['error']==([t] if expect and not cut else []) and z['updated']==int(learn and expect and not cut)));rows.append(z);print(s,a,t,expect,cut,z,flush=True);return z
 for s in range(n):
  a=r.randrange(na);t=(s+1)%n;check(s,a,t,True);edges[s,a]=t
  if pilot:break
 for (s,a),t in list(edges.items()):check(s,a,t,False)
 for (s,a),t in list(edges.items())[:1 if pilot else 3]:
  target=(t+1)%n;check(s,a,target,True,cut=True);check(s,a,t,False);check(s,a,target,True);edges[s,a]=target;check(s,a,target,False)
 pred=[{'s':s,'a':a,'expected':[t],'pred':p.predict(s,a)} for (s,a),t in edges.items()]
 plans=[]
 for s in range(n):
  for goal in range(n):
   if s==goal:continue
   d={goal:0};q=deque([goal])
   while q:
    t=q.popleft()
    for (u,a),v in edges.items():
     if v==t and u not in d:d[u]=d[t]+1;q.append(u)
   gold=[a for (u,a),v in edges.items() if u==s and s in d and d.get(v,999)==d[s]-1]
   ch,lat=p.plan(s,goal);plans.append(dict(s=s,goal=goal,expected=gold,pred=ch,latency_steps=lat,correct=bool(ch and set(ch)<=set(gold)) if gold else not ch))
   if pilot:break
  if pilot:break
 pp,w=p.g.export();np.savez_compressed(output.with_suffix('.npz'),contacts=pp,weights=w,cells=p.g.n,seed=seed,groups=p.groups,states=p.state,motor=p.motor,hip=p.hip,pred=p.pred,actual=p.actual,error=p.error,forward=p.fm,backward=p.bm,cmp=p.cmp,edges=np.array([[s,a,t] for (s,a),t in edges.items()]))
 result=dict(scope=__doc__,seed=seed,params=[igain,egain,wait],cells=p.g.n,contacts=len(w),rows=rows,predictions=pred,plans=plans,physical=p.g.b.summary(),elapsed_s=time.monotonic()-start);output.write_text(json.dumps(result,indent=2)+'\n');print('FINAL',sum(x['correct'] for x in rows),len(rows),sum(x['expected']==x['pred'] for x in pred),len(pred),sum(x['correct'] for x in plans),len(plans),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,default=3400);a.add_argument('--output',type=Path,required=True);a.add_argument('--igain',type=float,default=24);a.add_argument('--egain',type=float,default=3);a.add_argument('--wait',type=int,default=60);a.add_argument('--pilot',action='store_true');q=a.parse_args();run(q.seed,q.output,q.igain,q.egain,q.wait,q.pilot)
