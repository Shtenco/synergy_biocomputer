"""V61.3 separates a grammatical control boundary from the shared lexical
punctuation output. Both are driven by native spike paths, not host branching.
Tests cross-talk and strict terminal silence. Reconstructible topology.
"""
import argparse,json,random,ctypes as ct,os
from pathlib import Path
import numpy as np
import unify61 as u
import gate61 as g61

def extend(e,d,p,phase,inhibit,hold,outgoal,w2,period):
 g=e.g;l=e.l;active,meta=g61.extend(e,p,phase,inhibit,hold,outgoal,w2,period,36.,True)
 used=set(d['allocation']+d['episodes']+d['extra']);trained=e.pairs[:d['parent_cursor']];used|={e.pre[x] for _,x,y in trained}|{e.post[y] for _,x,y in trained};zones={x//5 for x in used};free=[x for x in e.pre if x not in used and x//5 not in zones];random.Random(61999).shuffle(free);boundary=free[0];collision=next(i for i,(_,x,y) in enumerate(e.pairs[d['parent_cursor']:],d['parent_cursor']) if e.pre[x] in set(d['allocation']+d['episodes']+d['extra']+[boundary]));assert boundary not in e.post
 def new(src,dst,delay=1):
  k=g.link([int(x) for x in src],[int(x) for x in dst],delay);p.links.append(k);return k
 def fixed(k,s,t,w,ex=1,delay=1):assert l.fixed34(k,int(s),int(t),w,ex,delay)==0
 # The corpus punctuation population remains a shared output. Only the
 # cognitive boundary population controls grammatical phase change.
 active.remove(phase[5]);newpaths=[]
 for w in p.word[4:]:
  k=new([w],[boundary],18);fixed(k,w,boundary,3.,1,18);newpaths.append(k)
 k=new([boundary],[w2[0]],18);fixed(k,boundary,w2[0],3.,1,18);newpaths.append(k)
 eos=w2[2];q=new([boundary,eos],[*p.selected.ravel(),period,*w2,*outgoal,*hold],1);assert l.relay29(boundary,q,.65)==0
 # Increase physical inhibitory contact count, not change the solver.
 for j in p.selected.ravel():
  for _ in range(2):fixed(q,boundary,j,36.,0,1)
 allgroups=set(map(int,[boundary,period,*w2,*outgoal,*hold,*p.selected.ravel(),*p.word,*p.state,*p.motor.ravel(),*p.hip.ravel(),*p.pred,*p.delaybank,*p.goalcue,*p.current,*p.actual,*p.error]))
 for j in sorted(allgroups):
  for _ in range(2):fixed(q,eos,j,36.,0,1)
 assert l.mark_auto36(q,20.)==0
 return active+newpaths,[q],dict(boundary=boundary,old_quench=inhibit[0],new_quench=q,old_period_to_my=phase[5],new_paths=newpaths,collision=collision,extra_reserved_word=e.voc[e.pre.index(boundary)],gate_meta=meta)

def negative(e,d,p,paths,active,inh,w2,outgoal):
 g=e.g;g.reset();p.mode(paths+active+inh);cb=np.array([*w2,*outgoal]);c=np.zeros(len(cb),int);r0=np.zeros(len(e.post),int)
 for step in range(5,361,5):
  r=g.advance([e.pre[e.ix['иначе']]] if step<=30 else [],5);c+=p.counts(r,cb);r0+=r[g.e[e.post]].sum(1).astype(int)
 return dict(lexical_hits=[e.voc[v] for v in np.flatnonzero(r0>=4)],unexpected_cognition=np.flatnonzero(c>=4).tolist(),counts=c.tolist(),exact=bool([e.voc[v] for v in np.flatnonzero(r0>=4)]==['.'] and not np.any(c>=4)))

def run(parent,out,start,stop,control):
 out.mkdir(parents=True,exist_ok=False);e,d,p,mem,phase,inh,paths,period,w2,hold,outgoal=u.load(parent);active,inh,meta=extend(e,d,p,phase,inh,hold,outgoal,w2,period);s,edges,goals=u.world();cases=[(i,s[0]) for i in range(4)]+[(0,s[1]),(1,s[2]),(2,s[1]),(3,s[2])];rows=[]
 for i,current in cases[start:stop]:
  rows.append(g61.probe(e,d,p,active,inh,paths,period,w2,hold,outgoal,i,current));u.tr.dump(out/'rows.json',dict(meta=meta,rows=rows,physical=e.g.b.summary()))
 if control:
  n=negative(e,d,p,paths,active,inh,w2,outgoal);print('PUNCTUATION NEGATIVE',n,flush=True);u.tr.dump(out/'negative.json',n)
  p.mode(paths+active+inh);lex=u.lexical(e,d['probe_ids']);expected=json.loads((parent.parent/'structure/summary.json').read_text())['lexical_before'];print('LEXICAL',lex,'exact',sum(x==y for x,y in zip(lex,expected)),flush=True);u.tr.dump(out/'lexical.json',dict(rows=lex,exact=sum(x==y for x,y in zip(lex,expected))))
 e.g.reset();p.mode(paths+active+inh);hashes=u.save_native(e,out/'checkpoint');u.tr.dump(out/'checkpoint/manifest.json',dict(files=hashes,base_checkpoint_manifest_sha256=u.tr.sha(parent/'checkpoint/manifest.json'),driver_sha256=u.tr.sha(Path(__file__)),gate_sha256=u.tr.sha(Path(g61.__file__)),meta=meta));print('SAVED',hashes,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--parent',type=Path,default=Path('joint'));a.add_argument('--out',type=Path,required=True);a.add_argument('--start',type=int,default=4);a.add_argument('--stop',type=int,default=6);a.add_argument('--control',action='store_true');q=a.parse_args();run(q.parent,q.out,q.start,q.stop,q.control)
