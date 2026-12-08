"""Restore V65 role metadata and test the exact saved native state.
No teaching or reconstruction of the new synapses at load. The original loader
reads all native graph links; metadata explicitly adds the new cognitive links
so that mode switching and lexical protection can account for them.
"""
import argparse,json
from pathlib import Path
import numpy as np
import run62 as r
import unify61 as u
import gate61 as gate

def load(cp):
 x=list(r.load(cp));e,d,p=x[:3];man=json.loads((cp/'manifest.json').read_text());ks=man['extra_cognitive_links'];assert len(set(p.links+ks))==len(p.links)+len(ks);p.links.extend(ks);x[3]+=ks
 return x,man

def main(a):
 a.out.mkdir(parents=True,exist_ok=False);x,man=load(a.cp);e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=x;g=e.g;bank=np.array(man['candidate_goal_groups'],np.int32);training=man['candidate_goal_training'];k=man['working_memory_link'];link=man['candidate_goal_link'];h=u.save_native(e,a.out/'roundtrip');exact={n:v==man['files'][n] for n,v in h.items()};assert all(exact.values());print('ROUNDTRIP',exact,flush=True)
 if a.cut=='goal':active.remove(link)
 if a.cut=='memory':active.remove(k)
 s,edges,goals=u.world();cases=[(0,s[0]),(1,s[0]),(2,s[1]),(3,s[2])];rows=[];idle=[]
 for n,(i,c) in enumerate(cases):
  if n:
   rr=g.advance([],600);idle.append(dict(goal=p.counts(rr,bank).tolist(),position=p.counts(rr,p.current).tolist(),speech=p.counts(rr,np.array([*p.word,period,*w2,*outgoal])).tolist()))
  original=g.advance;reset=g.reset;mode=p.mode;step=0;trace=[]
  def advance(groups=(),steps=5):
   nonlocal step
   step+=steps;rr=original(groups if step<=30 else [],steps);trace.append([step,p.counts(rr,p.current).tolist(),p.counts(rr,p.pred).tolist(),p.counts(rr,bank).tolist()]);return rr
  g.advance=advance
  if n:g.reset=lambda:None;p.mode=lambda ls:None
  try:z=gate.probe(e,d,p,active,inh,paths,period,w2,hold,outgoal,i,c)
  finally:g.advance=original;g.reset=reset;p.mode=mode
  cg=np.sum([t[3] for t in trace],axis=0);seen=np.flatnonzero(cg>=4).tolist();gold=u.oracle(edges,c,goals[i]);exp=next(([v] for src,v in training if edges[c,gold[0]]==src),[]);z.update(candidate_trace=trace,candidate_hits=seen,candidate_expected=exp,candidate_spikes=cg.tolist(),candidate_correct=seen==exp,position_spikes_after_pulse=sum(t[1][c] for t in trace if t[0]>30));rows.append(z);u.tr.dump(a.out/'result.json',dict(cut=a.cut,rows=rows,idle=idle,roundtrip=exact,physical=g.b.summary()));print('RESTORED',a.cut,i,c,'plan',z['two_exact'],'strict',z['strict_silent'],'goal',seen,'expected',exp,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--cut',choices=['none','goal','memory'],default='none');main(p.parse_args())
