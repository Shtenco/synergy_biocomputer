"""Experimental native replay loop for the two finite chain70 spans.
Each context-specific motor assembly replays its prior/produced pair via native
synapses and a delay relay. This is engineered context replay, not general free
speech. No host cue or reset after the initial two 3ms word pulses.
"""
import argparse,json,shutil
from pathlib import Path
from collections import Counter
import numpy as np
import expand69 as ex
import unify61 as u

def build(a):
 x,m=ex.load(a.cp);e,d,p,active,inh,paths,*_=x;g=e.g;l=e.l;pp,ww=g.export();used=set(m['context69_groups']+m['context69_order_groups']+m['motor70_groups']);spare=iter(int(j) for j in ex.SPARE if j not in used);ks=[];qs=[];start=len(m['context69_triples'])-sum(len(z['tokens'])-2 for z in m['chain70_spans'])
 for o,(_,w,t) in zip(m['motor70_groups'][start:],m['context69_triples'][start:]):
  q=next(spare);qs.append(q);src=e.pre[e.ix[w]];dst=e.pre[e.ix[t]]
  for s,v,delay in [(o,src,23),(o,q,23),(q,dst,a.delay)]:
   k=g.link([s],[v],delay);ks.append(k);p.links.append(k);assert l.fixed34(k,s,v,a.gain,1,delay)==0
 p1,w1=g.export();key=lambda p,w:Counter(tuple(z)+(int(v),) for z,v in zip(p,w.view('uint32')));assert not key(pp,ww)-key(p1,w1)
 g.reset();p.mode(paths+active+inh+ks);cp=a.out/'checkpoint';h=u.save_native(e,cp);shutil.copy2(a.cp/'steps.json',cp/'steps.json');h['steps.json']=u.tr.sha(cp/'steps.json');assert all(h[n]==m['files'][n] for n in ['base.bin','chem.bin','bank.bin','steps.json']);m.update(files=h,extra_cognitive_links=m['extra_cognitive_links']+ks,feedback70_links=ks,feedback70_relays=qs,feedback70_params=[a.gain,a.delay],graph_contacts=len(w1),cognitive_contacts=m['cognitive_contacts']+len(w1)-len(ww),parent_manifest_sha256=u.tr.sha(a.cp/'manifest.json'));u.tr.dump(cp/'manifest.json',m);print('FEEDBACK',len(w1)-len(ww),flush=True);return x,m

def trial(a,x,m):
 e,d,p,active,inh,paths,*_=x;g=e.g;l=e.l;mot=np.array(m['motor70_groups']);ctx=np.array(m['context69_groups']);ts=m['context69_triples'];rows=[]
 for s in m['chain70_spans'][a.start:a.stop]:
  prompt=s['tokens'][:2];g.reset();p.mode(m['context69_links']+m['motor70_links']+([m['feedback70_quench_link']] if a.cut and 'feedback70_quench_link' in m else [] if a.cut else m['feedback70_links']));l.f27_enable(1)
  for k in e.links.values():l.f27_link_enable(k,1)
  trace=[];last={};words=[];times=[]
  for step in range(5,a.steps+1,5):
   cue=prompt[0] if step<=30 else prompt[1] if step<=60 else None;z=g.advance([e.pre[e.ix[cue]]] if cue else [],5);v=z[g.e[mot]].sum(1).astype(int);cc=z[g.e[ctx]].sum(1).astype(int);pre=z[g.e[e.pre]].sum(1).astype(int);trace.append([step,v.tolist(),cc.tolist(),[(e.voc[j],int(pre[j])) for j in np.flatnonzero(pre)]])
   for j in np.flatnonzero(v>=4):
    j=int(j)
    if step-last.get(j,-1000)>20:words.append(ts[j][2]);times.append(step/10);print('OUT',step/10,ts[j][2],flush=True)
    last[j]=step
  row=dict(prompt=prompt,generated=words,expected=s['tokens'][2:],times_ms=times,exact=words==s['tokens'][2:],observed_ms=a.steps/10,trace=trace);rows.append(row);u.tr.dump(a.out/'result.json',dict(cursor=m['cursor'],cut=a.cut,params=m['feedback70_params'],rows=rows));print('RESULT',words,'exact',row['exact'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gain',type=float,default=3.);p.add_argument('--delay',type=int,default=23);p.add_argument('--steps',type=int,default=1000);p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=1);p.add_argument('--restore',action='store_true');p.add_argument('--cut',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);x,m=ex.load(a.cp) if a.restore else build(a);trial(a,x,m)
