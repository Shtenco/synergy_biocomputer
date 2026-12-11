"""Ordered native context-to-word chains, with readout-driven host feedback.
Select two disjoint known corpus spans before training; no gold supplied in inference.
A host replays the last two emitted tokens with a reset each step. Not continuous
physical free speech and not a held-out language generalization test.
"""
import argparse,json,shutil
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import expand69 as ex
import unify61 as u
import bench69 as b

def spans(e,m,n):
 tr=b.prefix(e,m['cursor']);tb=defaultdict(set)
 for s in tr:
  for v,w,t in zip(s,s[1:],s[2:]):tb[(v,w)].add(t)
 used={w for triple in m['context69_triples'] for w in triple};rows=[]
 for di in (2,3):
  for j in range(len(tr[di])-n+1):
   s=tr[di][j:j+n]
   if len(set(s))!=n or set(s)&used or any(not w.isalpha() for w in s):continue
   if any(len(tb[v,w])!=1 for v,w in zip(s,s[1:-1])):continue
   rows.append(dict(document=di,index=j,tokens=s));used.update(s);break
 assert len(rows)==2,rows
 return rows

def build(a):
 x,m=ex.load(a.cp);e,d,p,active,inh,paths,*_=x;g=e.g;l=e.l;rows=spans(e,m,a.length);print('SPANS',rows,flush=True);triples=[list(t) for r in rows for t in zip(r['tokens'],r['tokens'][1:],r['tokens'][2:])];used=set(m['context69_groups']+m['context69_order_groups']+m['motor70_groups']);spare=iter(int(j) for j in ex.SPARE if j not in used);pp,ww=g.export();ctx=[];order=[];motor=[];links=[];orderlinks=[];motorlinks=[]
 def link(src,dst,delay,ls):
  k=g.link(src,dst,delay);p.links.append(k);ls.append(k);return k
 def fixed(k,s,t,w,excit,delay):assert l.fixed34(k,int(s),int(t),w,excit,delay)==0
 for v,w,t in triples:
  h,q,o=next(spare),next(spare),next(spare);ctx.append(h);order.append(q);motor.append(o);pre=e.pre[e.ix[v]];last=e.pre[e.ix[w]];post=e.post[e.ix[t]]
  k=link([pre,last],[h],3,links);fixed(k,pre,h,.55,1,23);fixed(k,last,h,.55,1,1)
  out=link([h],[post],3,links);g.reset();l.f27_enable(0);g.advance([h],30);assert l.f30_capture_pre(out)==0;g.reset();g.advance([post],30);assert l.f30_observe_post(out,1.)==0;g.consolidate(out,12.,0.,2)
  k=link([last],[q],23,orderlinks);fixed(k,last,q,2.4,1,23);k=link([q],[h],1,orderlinks);assert l.relay29(q,k,.8)==0;fixed(k,q,h,12.,0,23)
  k=link([h,post],[o],1,motorlinks);fixed(k,h,o,.4,1,23);fixed(k,post,o,.15,1,1)
 p1,w1=g.export();key=lambda p,w:Counter(tuple(z)+(int(v),) for z,v in zip(p,w.view('uint32')));assert not key(pp,ww)-key(p1,w1)
 added=links+orderlinks+motorlinks;g.reset();p.mode(paths+active+inh+added);cp=a.out/'checkpoint';h=u.save_native(e,cp);shutil.copy2(a.cp/'steps.json',cp/'steps.json');h['steps.json']=u.tr.sha(cp/'steps.json');m.update(files=h,extra_cognitive_links=m['extra_cognitive_links']+added,context69_groups=m['context69_groups']+ctx,context69_triples=m['context69_triples']+triples,context69_links=m['context69_links']+links+orderlinks,context69_order_groups=m['context69_order_groups']+order,context69_order_links=m['context69_order_links']+orderlinks,motor70_groups=m['motor70_groups']+motor,motor70_links=m['motor70_links']+motorlinks,chain70_spans=rows,graph_contacts=len(w1),cognitive_contacts=m['cognitive_contacts']+len(w1)-len(ww),parent_manifest_sha256=u.tr.sha(a.cp/'manifest.json'));u.tr.dump(cp/'manifest.json',m);print('BUILT',len(triples),'contacts',len(w1)-len(ww),flush=True);return x,m

def generate(a,x,m):
 e,d,p,active,inh,paths,*_=x;g=e.g;l=e.l;mot=np.array(m['motor70_groups']);ts=m['context69_triples'];out=[]
 for row in m['chain70_spans'][a.start:a.stop]:
  prompt=row['tokens'][:2];hist=list(prompt);events=[];status='cap'
  for _ in range(a.max_tokens):
   g.reset();p.mode(m['motor70_links']+([] if a.cut else m['context69_links']));l.f27_enable(1)
   for k in e.links.values():l.f27_link_enable(k,1)
   c=np.zeros(len(mot),int);trace=[]
   for step in range(5,161,5):
    cue=hist[-2] if step<=30 else hist[-1] if step<=60 else None
    z=g.advance([e.pre[e.ix[cue]]] if cue else [],5);v=z[g.e[mot]].sum(1).astype(int);c+=v;trace.append([step,v.tolist()])
   hits=np.flatnonzero(c>=4).tolist();words=sorted(set(ts[j][2] for j in hits));events.append(dict(input=hist[-2:],motor_hits=hits,output_candidates=words,spikes=c.tolist(),trace=trace));
   if len(words)!=1:status='no_output' if not words else 'ambiguous';break
   hist.append(words[0]);print('TOKEN',hist[-3:],flush=True)
  score=hist==row['tokens'] and status=='no_output';out.append(dict(prompt=prompt,generated=hist[2:],expected=row['tokens'][2:],status=status,exact_span=score,events=events));u.tr.dump(a.out/'result.json',dict(cursor=m['cursor'],cut=a.cut,scope=__doc__,rows=out));print('GEN',hist,'expected',row['tokens'],'status',status,'exact',score,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--length',type=int,default=10);p.add_argument('--max-tokens',type=int,default=12);p.add_argument('--restore',action='store_true');p.add_argument('--build-only',action='store_true');p.add_argument('--cut',action='store_true');p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=2);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);x,m=ex.load(a.cp) if a.restore else build(a)
 if not a.build_only:generate(a,x,m)
