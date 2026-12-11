"""Finite context-confirmed emission bank: physical conjunction of learned
lexical output and contextual ensemble, without a host ngram decoder.
All ordinary lexical links are enabled on every trial. The output bank has one
engineered assembly per trained target; no general vocabulary claim.
"""
import argparse,json,shutil
from pathlib import Path
from collections import Counter
import numpy as np
import expand69 as ex
import unify61 as u

def build(a):
 x,m=ex.load(a.cp);e,d,p,active,inh,paths,*_=x;g=e.g;l=e.l;pp,ww=g.export();gs=m['context69_groups'];ts=m['context69_triples'];used=set(gs+m['context69_order_groups']);mot=list(map(int,[v for v in ex.SPARE if v not in used][:len(ts)]));assert len(mot)==len(ts);ks=[]
 for h,(_,_,t),o in zip(gs,ts,mot):
  post=e.post[e.ix[t]];k=g.link([h,post],[o],1);ks.append(k);p.links.append(k);assert l.fixed34(k,h,o,a.ctx,1,a.delay)==0;assert l.fixed34(k,post,o,a.lex,1,1)==0
 p1,w1=g.export();key=lambda p,w:Counter(tuple(z)+(int(v),) for z,v in zip(p,w.view('uint32')));assert not key(pp,ww)-key(p1,w1)
 g.reset();p.mode(paths+active+inh+ks);cp=a.out/'checkpoint';h=u.save_native(e,cp);shutil.copy2(a.cp/'steps.json',cp/'steps.json');h['steps.json']=u.tr.sha(cp/'steps.json');assert all(h[n]==m['files'][n] for n in ['base.bin','chem.bin','bank.bin','steps.json']);m.update(files=h,extra_cognitive_links=m['extra_cognitive_links']+ks,motor70_links=ks,motor70_groups=mot,motor70_params=[a.ctx,a.lex,a.delay],graph_contacts=len(w1),cognitive_contacts=m['cognitive_contacts']+len(w1)-len(ww),parent_manifest_sha256=u.tr.sha(a.cp/'manifest.json'));u.tr.dump(cp/'manifest.json',m);print('MOTOR',len(w1)-len(ww),mot,flush=True);return x,m

def trial(a,x,m):
 e,d,p,active,inh,paths,*_=x;g=e.g;l=e.l;mot=np.array(m['motor70_groups']);gs=np.array(m['context69_groups']);ts=m['context69_triples'];rows=[]
 for i,(prev,w,t) in enumerate(ts):
  if not a.start<=i<a.stop:continue
  for mode in a.modes.split(','):
   g.reset();p.mode(m['motor70_links']+([] if mode=='cut' else m['context69_links']));l.f27_enable(1)
   for k in e.links.values():l.f27_link_enable(k,1)
   seq={'ordered':[prev,w],'cut':[prev,w],'reverse':[w,prev],'first':[prev,None],'last':[None,w]}[mode];c=np.zeros(len(mot),int);cs=np.zeros(len(gs),int);trace=[]
   for step in range(5,161,5):
    cue=seq[0] if step<=30 else seq[1] if step<=60 else None
    z=g.advance([e.pre[e.ix[cue]]] if cue else [],5);v=z[g.e[mot]].sum(1).astype(int);c+=v;cs+=z[g.e[gs]].sum(1).astype(int);trace.append([step,v.tolist()])
   hit=np.flatnonzero(c>=4).tolist();ok=hit==([i] if mode=='ordered' else []);row=dict(i=i,context=[prev,w],target=t,mode=mode,hit=hit,words=[ts[j][2] for j in hit],spikes=c.tolist(),context_spikes=cs.tolist(),correct=ok,trace=trace);rows.append(row);u.tr.dump(a.out/'result.json',dict(cursor=m['cursor'],params=m['motor70_params'],rows=rows));print(i,mode,hit,c.tolist(),ok,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--ctx',type=float,default=.55);p.add_argument('--lex',type=float,default=.55);p.add_argument('--delay',type=int,default=23);p.add_argument('--restore',action='store_true');p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=8);p.add_argument('--modes',default='ordered,cut,reverse,first,last');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);x,m=ex.load(a.cp) if a.restore else build(a);trial(a,x,m)
