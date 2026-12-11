"""Experimental local E-I speech quench after motor activation.
Keep the original global auto-GABA link unchanged. No software deduplication.
"""
import argparse,json,shutil
from pathlib import Path
from collections import Counter
import expand69 as ex
import unify61 as u

def main(a):
 a.out.mkdir(parents=True,exist_ok=False);x,m=ex.load(a.cp);e,d,p,active,inh,paths,*_=x;g=e.g;l=e.l;pp,ww=g.export();start=len(m['context69_triples'])-sum(len(z['tokens'])-2 for z in m['chain70_spans']);motor=m['motor70_groups'][start:];ctx=m['context69_groups'][start:];k=g.link(motor,motor+ctx,1);p.links.append(k)
 for o,h in zip(motor,ctx):
  assert l.relay29(o,k,a.relay)==0
  for target in ((o,) if a.motor_only else (o,h)):
   for _ in range(a.repeats):assert l.fixed34(k,o,target,a.gain,0,a.delay)==0
 p1,w1=g.export();key=lambda p,w:Counter(tuple(z)+(int(v),) for z,v in zip(p,w.view('uint32')));assert not key(pp,ww)-key(p1,w1)
 g.reset();p.mode(paths+active+inh+[k]);cp=a.out/'checkpoint';h=u.save_native(e,cp);shutil.copy2(a.cp/'steps.json',cp/'steps.json');h['steps.json']=u.tr.sha(cp/'steps.json');assert all(h[n]==m['files'][n] for n in ['base.bin','chem.bin','bank.bin','steps.json']);m.update(files=h,extra_cognitive_links=m['extra_cognitive_links']+[k],feedback70_links=m['feedback70_links']+[k],feedback70_quench_link=k,feedback70_quench_params=[a.gain,a.relay,a.repeats,a.delay,a.motor_only],graph_contacts=len(w1),cognitive_contacts=m['cognitive_contacts']+len(w1)-len(ww),parent_manifest_sha256=u.tr.sha(a.cp/'manifest.json'));u.tr.dump(cp/'manifest.json',m);print('QUENCH',len(w1)-len(ww),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--delay',type=int,default=1);p.add_argument('--motor-only',action='store_true');p.add_argument('--gain',type=float,default=36.);p.add_argument('--relay',type=float,default=.8);p.add_argument('--repeats',type=int,default=2);main(p.parse_args())
