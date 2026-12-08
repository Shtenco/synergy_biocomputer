"""Two distinct cue episodes on one trajectory, no reset between them.
The input gap is fixed before the experiment; not an autonomous episode scheduler.
"""
import argparse,json,time,ctypes as ct
from pathlib import Path
import numpy as np
import run62 as r
import unify61 as u
import gate61 as gate

def run(a):
 a.out.mkdir(parents=True,exist_ok=False);e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=r.load(a.cp);g=e.g
 if a.tau is not None:
  e.l.mark_auto36.argtypes=[ct.c_int,ct.c_float];e.l.mark_auto36.restype=ct.c_int;assert e.l.mark_auto36(inh[0],a.tau)==0
 s,edges,goals=u.world();first=gate.probe(e,d,p,active,inh,paths,period,w2,hold,outgoal,a.first,s[0]);time1=g.b.summary()['simulated_ms'];u.tr.dump(a.out/'first.json',first)
 bank=np.array([*p.word,period,*w2,*outgoal],np.int32);counts=np.zeros(len(bank),int);idle=[]
 for j in range(0,a.gap,50):
  n=min(50,a.gap-j);rr=g.advance(steps=n);z=p.counts(rr,bank);counts+=z;idle.append([j+n,z.tolist()]);
 time2=g.b.summary()['simulated_ms'];u.tr.dump(a.out/'idle.json',dict(steps=a.gap,counts=counts.tolist(),trace=idle,time_before=time1,time_after=time2));print('IDLE',time1,time2,counts.tolist(),flush=True)
 # Suppress only the driver reset, not any physical operation in the solver.
 reset=g.reset;g.reset=lambda:None
 advance=g.advance;cue_counts=np.zeros(2,int);cue_groups=[d['episodes'][a.second],int(p.current[s[0]])]
 def traced(groups=(),steps=30):
  z=advance(groups,steps);cue_counts[:]+=p.counts(z,np.array(cue_groups));return z
 g.advance=traced
 try:second=gate.probe(e,d,p,active,inh,paths,period,w2,hold,outgoal,a.second,s[0])
 finally:g.reset=reset;g.advance=advance
 time3=g.b.summary()['simulated_ms'];res=dict(first=first,second=second,idle_steps=a.gap,idle_speech_counts=counts.tolist(),times=[time1,time2,time3],gap_ms=a.gap*.1,tau_ms=a.tau,second_cue_spikes=cue_counts.tolist(),reset_between=False,physical=g.b.summary());u.tr.dump(a.out/'result.json',res);print('CONTINUOUS',first['two_exact'],first['strict_silent'],second['two_exact'],second['strict_silent'],second['goal_hits'],second['selected'],second['predicted'],time3,'cue',cue_counts.tolist(),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gap',type=int,default=600);p.add_argument('--tau',type=float);p.add_argument('--first',type=int,default=0);p.add_argument('--second',type=int,default=1);run(p.parse_args())
