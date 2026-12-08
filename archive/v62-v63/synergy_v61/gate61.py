"""Physical context-veto extension to the preserved V61 joint checkpoint.
No changes to base solver or existing learned contacts. Original gates remain
in the graph but are disabled in the new experimental mode.
"""
import argparse,ctypes as ct,json,time,os
from pathlib import Path
import numpy as np
import unify61 as u

def extend(e,p,phase,inhibit,hold,outgoal,w2,period,gain=36.,long_stop=False):
 g=e.g;l=e.l;goalword=w2[1];eos=w2[2]
 # phase layout: five outcome->period, two grammar links, then 4 links per goal.
 old_gates=[phase[7+4*z+2] for z in range(5)];active=[x for x in phase if x not in old_gates]
 def new(src,dst,delay=1):
  k=g.link([int(x) for x in src],[int(x) for x in dst],delay);p.links.append(k);return k
 def fixed(k,s,d,w,ex=1,delay=1):assert l.fixed34(k,int(s),int(d),w,ex,delay)==0
 # Retrieval from goal memory continuously drives interneurons which veto all
 # competing labels. The common word 'goal' drives all candidates.
 veto=new(hold,outgoal,1)
 for z in range(5):
  assert l.relay29(int(hold[z]),veto,.4)==0
  for j in range(5):
   if j!=z:fixed(veto,hold[z],outgoal[j],gain,0,1)
 trigger=new([goalword],outgoal,3)
 for j in outgoal:fixed(trigger,goalword,j,3.,1,3)
 # EOS suppresses further repeated clause output, independent of context veto.
 stop=new([eos],[period,*w2[:2],*outgoal,*hold,*p.selected.ravel()],1);assert l.relay29(int(eos),stop,.4)==0
 for j in [period,*w2[:2],*outgoal,*hold,*p.selected.ravel()]:fixed(stop,eos,j,36.,0,1)
 if long_stop:
  # Native long-decay GABA pathway already tagged for phase quenching.
  # EOS activates the same long-decay pathway, including all recurrent
  # planning and speech populations, without erasing their learned weights.
  allgroups=set(map(int,[period,*w2,*outgoal,*hold,*p.selected.ravel(),*p.word,*p.state,*p.motor.ravel(),*p.hip.ravel(),*p.pred,*p.delaybank,*p.goalcue,*p.current,*p.actual,*p.error]))
  for j in sorted(allgroups):fixed(inhibit[0],eos,j,36.,0,1)
 return active+[veto,trigger,stop],dict(old_gates=old_gates,veto=veto,trigger=trigger,stop=stop,long_stop=long_stop)

def probe(e,d,p,active,inhibit,paths,period,w2,hold,outgoal,i,current,cut=False,steps=360):
 g=e.g;g.reset();p.mode(paths+active+([] if cut else inhibit));s,edges,goals=u.world();banks=[p.goalcue,p.selected.ravel(),p.pred,p.word,np.array([period,*w2,*outgoal]),np.array(hold)];cs=[np.zeros(len(b),int) for b in banks];first=[[None]*len(b) for b in banks];traces=[]
 for step in range(5,steps+1,5):
  rr=g.advance(([d['episodes'][i]] if step<=95 else [])+([int(p.current[current])] if step<=120 else []),5);trace=[]
  for j,b in enumerate(banks):
   cc=p.counts(rr,b);cs[j]+=cc;trace.append(cc.tolist())
   for k,v in enumerate(cs[j]):
    if v>=4 and first[j][k] is None:first[j][k]=step
  traces.append([step,*trace])
 hits,sel,pred=[np.flatnonzero(c>=4).tolist() for c in cs[:3]];ev=sorted([t,j] for j,t in enumerate(first[3]) if t is not None);ev2=sorted([t,j] for j,t in enumerate(first[4]) if t is not None);gold=u.oracle(edges,current,goals[i]);exp=[0,1+gold[0],3,4+edges[current,gold[0]]];exp2=[0,1,2,4+goals[i],3];boundary=first[4][0];late=[(trc[0],j,c) for trc in traces if boundary is not None and trc[0]>boundary+10 for j,c in enumerate(trc[2]) if c];one=[j for t,j in ev]==exp and hits==[goals[i]] and sel==[2*current+gold[0]] and pred==[edges[current,gold[0]]];two=bool(one and [j for _,j in ev2]==exp2 and ev[-1][0]<ev2[0][0] and not late);eos_time=first[4][3];late_speech=[(x[0],sum(x[4])+sum(x[5])) for x in traces if eos_time is not None and x[0]>eos_time+10 and (sum(x[4])+sum(x[5]))];row=dict(late_speech=late_speech,strict_silent=bool(two and not late_speech),episode=i,current=current,goal=goals[i],cut=cut,goal_hits=hits,selected=sel,predicted=pred,events=ev,events2=ev2,expected=exp,expected2=exp2,one_exact=bool(one),two_exact=two,late_selectors=late,hold_hits=np.flatnonzero(cs[5]>=4).tolist(),trace=traces)
 print('GATE',i,current,'cut',cut,'first',ev,'second',ev2,'sel',sel,'pred',pred,'hold',row['hold_hits'],'late',len(late),'exact',one,two,flush=True);return row

def run(parent,out,gain,cut,long_stop=False,all_cases=False):
 out.mkdir(parents=True,exist_ok=False);e,d,p,memory,phase,inhibit,paths,period,w2,hold,outgoal=u.load(parent);active,meta=extend(e,p,phase,inhibit,hold,outgoal,w2,period,gain,long_stop)
 s,edges,goals=u.world();rows=[]
 cases=[(i,s[0]) for i in range(4)]+[(0,s[1]),(1,s[2]),(2,s[1]),(3,s[2])] if all_cases else [(i,s[0]) for i in range(2)]
 for i,current in cases:
  rows.append(probe(e,d,p,active,inhibit,paths,period,w2,hold,outgoal,i,current,cut));u.tr.dump(out/'rows.json',dict(gain=gain,meta=meta,rows=rows,physical=e.g.b.summary()))
 e.g.reset();p.mode(paths+active+inhibit);hashes=u.save_native(e,out/'checkpoint');u.tr.dump(out/'checkpoint/manifest.json',dict(files=hashes,base_checkpoint_manifest_sha256=u.tr.sha(parent/'checkpoint/manifest.json'),driver_sha256=u.tr.sha(Path(__file__)),gain=gain,meta=meta));print('SAVED',hashes,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--parent',type=Path,default=Path('joint'));a.add_argument('--out',type=Path,required=True);a.add_argument('--gain',type=float,default=36.);a.add_argument('--cut',action='store_true');a.add_argument('--long-stop',action='store_true');a.add_argument('--all-cases',action='store_true');q=a.parse_args();run(q.parent,q.out,q.gain,q.cut,q.long_stop,q.all_cases)
