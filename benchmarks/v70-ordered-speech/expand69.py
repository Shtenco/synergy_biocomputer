"""Separate native context-bank expansion; remap every old cell and group.
Preserve the exact original solver. Migration may alter cross-zone adjacency.
Only accepted after independent native snapshot and cognitive regressions.
"""
import argparse,os,json,shutil,ctypes as ct
from pathlib import Path
import numpy as np
import migrate62 as m
import run62 as rr
import restore65 as r
import unify61 as u
OLD=58700;NEW=60700;CUT=29300;DELTA=1000
M=np.arange(OLD,dtype=np.int32);M[CUT:]+=DELTA;GM=M[::20]//20;ZM=M[::100]//100
SPARE=np.setdiff1d(np.arange(NEW//20),GM)
orig=dict(NEW=m.NEW,GM=m.GM.copy(),NEW_G=m.NEW_G.copy())
def load(cp):
 # Compose the original V61->V62 map with the independent V62->V69 map.
 old=(m.NEW,m.GM,m.NEW_G)
 m.NEW=NEW;m.GM=GM[orig['GM']];m.NEW_G=GM[orig['NEW_G']]
 try:return r.load(cp)
 finally:m.NEW,m.GM,m.NEW_G=old

def build(a):
 a.out.mkdir(parents=True,exist_ok=False);dest=a.out/'checkpoint';dest.mkdir();fresh=a.out/'fresh';fresh.mkdir()
 old=json.loads((a.cp/'manifest.json').read_text());assert all(u.tr.sha(a.cp/k)==v for k,v in old['files'].items())
 x,_=r.load(a.cp);pp,ww=x[0].g.export();del x
 # Use the original migration readers with the new coordinate map.
 names=['OLD','NEW','CUT','DELTA','H','HN','M','ZM','GM','NEW_IDS','NEW_G','PARENT'];saved={k:getattr(m,k) for k in names}
 m.OLD=OLD;m.NEW=NEW;m.CUT=CUT;m.DELTA=DELTA;m.H=OLD//2;m.HN=NEW//2;m.M=M;m.ZM=ZM;m.GM=GM;m.NEW_IDS=np.setdiff1d(np.arange(NEW),M);m.NEW_G=SPARE;m.PARENT=a.cp
 try:
  os.environ['BIO_ENGINE']=str(m.ENG);g=m.Graph(NEW//20,NEW,u.SEED,4);l=g.lib
  for name,args,ret in [('configure36',[ct.c_int,ct.c_float],None),('configure_chem37',[ct.c_int],ct.c_int),('init31',[ct.c_float],ct.c_int),('enable31',[ct.c_int],None)]:f=getattr(l,name);f.argtypes=args;f.restype=ret
  l.configure36(2,0);assert l.configure_chem37(1)==0;l.configure(1,1);assert l.init31(.001)==0;l.enable31(1)
  for name,(fn,_) in u.tr.FILES.items():f=getattr(l,fn);f.argtypes=[ct.c_char_p];f.restype=ct.c_int;assert f(os.fsencode(fresh/name))==0
  audit=dict(base=m.base(fresh,dest),bank=m.bank(fresh,dest),chem=m.chem(fresh,dest),graph=m.graph(dest));print('MIGRATED',audit,flush=True)
 finally:
  for k,v in saved.items():setattr(m,k,v)
 shutil.copy2(a.cp/'steps.json',dest/'steps.json');man=dict(old)
 for k in ['candidate_goal_groups','cycle67_relays','phase_boundary']:
  if k in man:man[k]=GM[np.asarray(man[k],dtype=np.int32)].tolist()
 man.update(files={k:u.tr.sha(dest/k) for k in [*u.tr.FILES,'steps.json']},parent_manifest_sha256=u.tr.sha(a.cp/'manifest.json'),context_expansion=dict(old_cells=OLD,new_cells=NEW,old_groups=OLD//20,new_groups=NEW//20,spare_groups=SPARE.tolist(),mapping='i+1000 if i>=29300 else i',migration_audit=audit));u.tr.dump(dest/'manifest.json',man)
 xx,_=load(dest);e=xx[0];p1,w1=e.g.export();expected=pp.copy();expected[:,:2]=M[expected[:,:2]]
 # Native graph export indexes: post, pre, link, excitatory, delay.
 # Check multisets rather than ordering, to accommodate new rows.
 from collections import Counter
 def keys(p,w):return Counter(tuple(z)+(int(v),) for z,v in zip(p,w.view('uint32')))
 assert keys(expected,ww)==keys(p1,w1),'graph coordinate migration mismatch'
 h=u.save_native(e,a.out/'roundtrip');exact={k:v==man['files'][k] for k,v in h.items()};assert all(exact.values());u.tr.dump(a.out/'audit.json',dict(old_graph_contacts=len(ww),remapped_exact=len(w1),native_roundtrip=exact,spare_groups=SPARE.tolist(),physical=e.g.b.summary()));print('EXPAND OK',len(w1),exact,'SPARE',len(SPARE),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);build(p.parse_args())
