"""Four successive recall/planning episodes on one native trajectory.
Only first probe resets and configures mode. Later probes apply external cues
at predetermined times; no host-driven intermediate plan or sentence choice.
Optional brief cue test truncates externally provided episode and position pulses.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import run62 as r
import unify61 as u
import gate61 as gate

def run(a):
 a.out.mkdir(parents=True,exist_ok=False);e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=r.load(a.cp);g=e.g
 s,edges,goals=u.world();cases=[(0,s[0]),(1,s[0]),(2,s[1]),(3,s[2])];rows=[];idle=[];mode=p.mode;reset=g.reset;advance=g.advance
 bank=np.array([*p.word,period,*w2,*outgoal],np.int32)
 for n,(episode,current) in enumerate(cases):
  if n:
   t0=g.b.summary()['simulated_ms'];c=np.zeros(len(bank),int);sel=np.zeros(p.selected.size,int)
   for k in range(0,a.gap,50):
    x=advance(steps=min(50,a.gap-k));c+=p.counts(x,bank);sel+=p.counts(x,p.selected.ravel())
   idle.append(dict(before_ms=t0,after_ms=g.b.summary()['simulated_ms'],speech=c.tolist(),selectors=sel.tolist()));print('IDLE',n,sum(c),sum(sel),flush=True)
   g.reset=lambda:None;p.mode=lambda ls:None
  step=0
  def cue(groups=(),steps=30):
   nonlocal step
   step+=steps
   filtered=[x for x in groups if (x!=d['episodes'][episode] or step<=a.episode_pulse) and (x!=int(p.current[current]) or step<=a.current_pulse)]
   return advance(filtered,steps)
  g.advance=cue
  try:z=gate.probe(e,d,p,active,inh,paths,period,w2,hold,outgoal,episode,current)
  finally:g.advance=advance;g.reset=reset;p.mode=mode
  z['simulated_ms_end']=g.b.summary()['simulated_ms'];rows.append(z)
  u.tr.dump(a.out/'result.json',dict(scope=__doc__,rows=rows,idle=idle,reset_between=False,mode_changed_between=False,gap_ms=a.gap*.1,episode_pulse_ms=a.episode_pulse*.1,current_pulse_ms=a.current_pulse*.1,physical=g.b.summary()))
 print('CHAIN',sum(z['two_exact'] for z in rows),sum(z['strict_silent'] for z in rows),len(rows),'idle_spikes',sum(sum(x['speech']) for x in idle),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gap',type=int,default=600);p.add_argument('--episode-pulse',type=int,default=95);p.add_argument('--current-pulse',type=int,default=120);run(p.parse_args())
