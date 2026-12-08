"""Expanded shared-state experiments. Parent V61 is immutable; migrated bank topology is explicit and manifest checked."""
import argparse,ctypes as ct,json,os,time,sys
from pathlib import Path
import numpy as np
import migrate62 as m
import unify61 as u
import direct_restore61 as dr
import gate61 as gate
import explore61 as ex
import isolate61 as iso
R=m.R

def parse_graph(path):
 with path.open('rb') as f:
  _,h=m.header(f,96,'<Q14Ii7f');m.vec(f,8);m.vec(f,1);ref=m.vec(f,28);regs=[m.vec(f,4).view('<i4').ravel().copy() for _ in range(4)];links=[]
  for _ in range(h[6]):
   n,delay,pending=m.struct.unpack('<3i',m.read_exact(f,12));s=m.vec(f,4).view('<i4').ravel().copy();d=m.vec(f,4).view('<i4').ravel().copy();[m.vec(f,4) for j in range(4)];links.append((s,d,delay))
 return h,ref,regs,links

def bindings(src,dst):
 for key,v in vars(src).items():
  if isinstance(v,ct._CFuncPtr):
   f=getattr(dst,key);f.argtypes=v.argtypes;f.restype=v.restype

def load(cp=R/'expanded'):
 # Reconstruct Python role metadata from the original V61, never re-teach it.
 e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=dr.restore();old=e.g
 man=json.loads((cp/('migration.json' if (cp/'migration.json').exists() else 'manifest.json')).read_text());assert all(u.tr.sha(cp/k)==v for k,v in man['files'].items());assert man['engine_sha256']==u.tr.sha(m.ENG) and man['source_sha256']==u.tr.sha(m.SRC)
 os.environ['BIO_ENGINE']=str(m.ENG);g=m.Graph(m.NEW//20,m.NEW,u.SEED,4);l=g.lib;bindings(old.lib,l)
 l.configure36(2,0);assert l.configure_chem37(1)==0;l.configure(1,1);assert l.init31(.001)==0;l.enable31(1)
 # Bank must be initialized before graph link creation.
 h,refs,regs,links=parse_graph(cp/'graph.bin')
 for i,(s,t,delay) in enumerate(links):assert g.link(s,t,delay)==i
 assert l.register34(len(regs[0]),*regs)==0
 for row in refs:
  motor,hip,fwd,rev,elig,expl,cortex=m.struct.unpack('<4if2i',row.tobytes());assert l.motor34(motor,hip,fwd,rev)==0
  if expl>=0:assert l.auxiliary34(motor,expl,cortex)==0
 for name,(_,fn) in u.tr.FILES.items():u.tr.check(getattr(l,fn)(os.fsencode(cp/name)),fn)
 # Preserve every existing logical assignment, except 92 untrained lexical inputs.
 reserved=list(d['allocation']+d['episodes']+d['extra'])+[json.loads((dr.ROOT/'isolated/checkpoint/manifest.json').read_text())['meta']['boundary']]
 assert len(set(reserved))==92
 oldpre=e.pre[:];oldpost=e.post[:];old_pairs=e.pairs[:d['parent_cursor']]
 assert not set(reserved)&{oldpre[x] for _,x,y in old_pairs};assert not set(reserved)&set(oldpost)
 replace=dict(zip(reserved,map(int,m.NEW_G[:len(reserved)])))
 e.pre=[replace.get(x,int(m.GM[x])) for x in oldpre];e.post=[int(m.GM[x]) for x in oldpost];assert len(set(e.pre+e.post))==len(e.pre)+len(e.post)
 assert not set(e.pre+e.post)&{int(m.GM[x]) for x in reserved}
 for k,v in vars(p).copy().items():
  if isinstance(v,np.ndarray):setattr(p,k,m.GM[v].astype(np.int32))
 p.g=g;p.lib=l;e.g=g;e.l=l;e.n=m.NEW
 for k in ['allocation','episodes','extra']:d[k]=[int(m.GM[x]) for x in d[k]]
 d['reserved_input_remap']={str(e.voc[oldpre.index(k)]):v for k,v in replace.items()};d['remaining_collisions']=0
 w2=[int(m.GM[x]) for x in w2];hold=[int(m.GM[x]) for x in hold];outgoal=[int(m.GM[x]) for x in outgoal];period=int(m.GM[period]);
 if 'link_order' in man:e.links={int(w):int(k) for w,k in man['link_order']}
 if 'terminal_link' in man:p.links.append(man['terminal_link']);active=active+[man['terminal_link']]
 return e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp

def snapshot(e,cp,extra):
 hashes=u.save_native(e,cp);u.tr.dump(cp/'manifest.json',dict(files=hashes,engine_sha256=u.tr.sha(m.ENG),source_sha256=u.tr.sha(m.SRC),link_order=[[int(w),int(k)] for w,k in e.links.items()],**extra));return hashes

def main(a):
 a.out.mkdir(parents=True,exist_ok=False);e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=load(a.cp);g=e.g;l=e.l
 if a.mode=='roundtrip':
  h=u.save_native(e,a.out/'roundtrip');man=json.loads((a.cp/('migration.json' if (a.cp/'migration.json').exists() else 'manifest.json')).read_text());r={k:v==man['files'][k] for k,v in h.items()};assert all(r.values());u.tr.dump(a.out/'result.json',dict(roundtrip=r,remap=d['reserved_input_remap'],remaining_collisions=d['remaining_collisions'],physical=g.b.summary()));print('ROUNDTRIP',r,'REMAP',len(d['reserved_input_remap']),flush=True);return
 if a.mode=='regress':
  s,edges,goals=u.world();cases=[(i,s[0]) for i in range(4)]+[(0,s[1]),(1,s[2]),(2,s[1]),(3,s[2])];rows=[]
  for i,c in cases[a.start:a.stop]:
   row=gate.probe(e,d,p,active,inh,paths,period,w2,hold,outgoal,i,c);rows.append(row);u.tr.dump(a.out/'rows.json',dict(rows=rows,physical=g.b.summary()))
  if a.controls:
   pred=[dict(action=k,expected=[v],got=p.predict(0,k)) for k,v in [(0,1),(1,3)]];exhausted=ex.explore(e,p,nov,comp,0,{(0,0):1,(0,1):3});p.mode(paths+active+inh);lex=u.lexical(e,d['probe_ids']);ref=json.loads((dr.ROOT/'structure/summary.json').read_text())['lexical_before'];res=dict(predictions=pred,exhausted=exhausted,lexical=lex,lexical_exact=sum(x==y for x,y in zip(lex,ref)),physical=g.b.summary());u.tr.dump(a.out/'controls.json',res);print('CONTROLS',res['lexical_exact'],pred,exhausted['action'],flush=True)
 if a.mode=='quench':
  # A fast parallel inhibitory terminal pathway complements slow GABA. The
  # EOS population itself activates inhibitory relay cells; no host trigger.
  eos=w2[2];k=g.link([eos],list(map(int,p.word)),1);p.links.append(k);assert l.relay29(eos,k,.8)==0
  for j in p.word:
   for _ in range(a.repeats):assert l.fixed34(k,eos,int(j),36.,0,1)==0
  g.reset();p.mode(paths+active+inh+[k]);h=snapshot(e,a.out/'checkpoint',dict(terminal_link=k,terminal_repeats=a.repeats,parent=str(a.cp.name)));print('QUENCH CHECKPOINT',h,flush=True)
  s,edges,goals=u.world();cases=[(i,s[0]) for i in range(4)]+[(0,s[1]),(1,s[2]),(2,s[1]),(3,s[2])];rows=[]
  for i,c in cases[a.start:a.stop]:
   row=gate.probe(e,d,p,active+[k],inh,paths,period,w2,hold,outgoal,i,c);rows.append(row);u.tr.dump(a.out/'rows.json',dict(rows=rows,physical=g.b.summary(),terminal_link=k,repeats=a.repeats))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['roundtrip','regress','quench']);p.add_argument('--cp',type=Path,default=R/'expanded');p.add_argument('--out',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=8);p.add_argument('--controls',action='store_true');p.add_argument('--repeats',type=int,default=2);main(p.parse_args())
