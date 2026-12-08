"""Lossless coordinate migration of V61 native snapshots. Only previously untrained lexical inputs are reassigned. New cells are initialized by the original solver. Old zone adjacency may change at insertion boundaries; no claim of identical future trajectories."""
import os,sys,struct,json,hashlib,ctypes as ct
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent; P=R.parent/'synergy_v61';sys.path.insert(0,str(P))
import unify61 as u
from graph27 import Graph
OLD=56700; NEW=58700; CUT=28300; DELTA=1000; H=OLD//2; HN=NEW//2
M=np.arange(OLD,dtype=np.int32);M[CUT:]+=DELTA
ZM=M[::100]//100;GM=M[::20]//20
NEW_IDS=np.setdiff1d(np.arange(NEW),M);NEW_G=np.setdiff1d(np.arange(NEW//20),GM)
ENG=R/'engine/deep_v62.so';SRC=R/'engine/deep_v62.cpp';PARENT=P/'explore/checkpoint'

def read_exact(f,n):
 b=f.read(n);assert len(b)==n,(len(b),n);return b

def raw(f,n,w):return np.frombuffer(read_exact(f,n*w),dtype=np.uint8).reshape(n,w).copy()
def field(a,offset,dtype='<i4'):return np.ndarray((len(a),),dtype=dtype,buffer=a,offset=offset,strides=(a.shape[1],))
def remap_index(a,off,mp):
 v=field(a,off);mask=v>=0;assert np.all(v[mask]<len(mp));v[mask]=mp[v[mask]]
def remap_syn(a):remap_index(a,0,M)
def header(f,n,fmt):
 b=bytearray(read_exact(f,n));return b,list(struct.unpack_from(fmt,b))
def write_header(f,b,fmt,h):struct.pack_into(fmt,b,0,*h);f.write(b)
def move_rows(old,new,mp,transform=None):
 orig=old.copy();
 if transform:transform(old)
 new[mp]=old
 assert np.array_equal(new[mp],old)
 return len(orig)
def vec(f,w):
 n=struct.unpack('<Q',read_exact(f,8))[0];return raw(f,n,w)
def wvec(f,a):f.write(struct.pack('<Q',len(a)));f.write(a.tobytes())
def group_array(a):remap_index(a,0,GM)

def fresh():
 os.environ['BIO_ENGINE']=str(ENG);g=Graph(NEW//20,NEW,u.SEED,4);l=g.lib
 for name,args,ret in [('configure36',[ct.c_int,ct.c_float],None),('configure_chem37',[ct.c_int],ct.c_int),('init31',[ct.c_float],ct.c_int),('enable31',[ct.c_int],None)]:f=getattr(l,name);f.argtypes=args;f.restype=ret
 l.configure36(2,0);assert l.configure_chem37(1)==0;l.configure(1,1);assert l.init31(.001)==0;l.enable31(1)
 dest=R/'fresh';dest.mkdir(exist_ok=True)
 for name,(fn,_) in u.tr.FILES.items():
  f=getattr(l,fn);f.argtypes=[ct.c_char_p];f.restype=ct.c_int;assert f(os.fsencode(dest/name))==0
 return dest

def base(fresh,dest):
 fmt='<QQ9I';audit={}
 with (PARENT/'base.bin').open('rb') as a,(fresh/'base.bin').open('rb') as b,(dest/'base.bin').open('wb') as c:
  h,old=header(a,56,fmt);_,new=header(b,56,fmt);assert old[2]==OLD and new[2]==NEW and old[7:10]==new[7:10] and old[-1]==0
  old[2]=NEW;write_header(c,h,fmt,old)
  def cells(x):remap_index(x,1800,ZM);remap_index(x,1804,M)
  def rows(name,no,nn,w,mp,fn=None):
   x=raw(a,no,w);y=raw(b,nn,w);audit[name]=move_rows(x,y,mp,fn);c.write(y.tobytes())
  rows('cell_records',OLD,NEW,1808,M,cells)
  lm=(M[:,None]*16+np.arange(16)).ravel();rows('local_synapses',OLD*16,NEW*16,28,lm,remap_syn);del lm
  bm=((M[H:,None]-HN)*64+np.arange(64)).ravel();rows('bridge_synapses',H*64,HN*64,28,bm,remap_syn);del bm
  rows('zones',OLD//100,NEW//100,132,ZM)
  for j in range(24):rows('history_'+str(j),OLD,NEW,1,M)
  for name,w in [('ever',1),('prev_soma',4),('prev_pre',4),('arrivals',8),('releases',8),('bad',8),('changed',8),('relsum',8),('minv',4),('maxv',4)]:rows(name,OLD,NEW,w,M)
  assert a.read()==b.read()==b''
 return audit

def bank(fresh,dest):
 fmt='<4Q5I';mp=np.r_[ (M[:H,None]*16+np.arange(16)).ravel(),(HN*16+(M[H:,None]-HN)*80+np.arange(80)).ravel() ];assert len(mp)==OLD*48
 with (PARENT/'bank.bin').open('rb') as a,(fresh/'bank.bin').open('rb') as b,(dest/'bank.bin').open('wb') as c:
  h,old=header(a,56,fmt);_,new=header(b,56,fmt);assert old[1]==old[2]==OLD*48 and new[1]==new[2]==NEW*48
  old[1]=old[2]=new[1];old[4]=NEW;write_header(c,h,fmt,old)
  x=raw(a,OLD*48,28);y=raw(b,NEW*48,28);n=move_rows(x,y,mp,remap_syn);c.write(y.tobytes());assert a.read()==b.read()==b''
 return n

def chem(fresh,dest):
 fmt='<Q7I2f';out={}
 with (PARENT/'chem.bin').open('rb') as a,(fresh/'chem.bin').open('rb') as b,(dest/'chem.bin').open('wb') as c:
  h,old=header(a,48,fmt);_,new=header(b,48,fmt);assert old[1]==OLD and new[1]==NEW and old[5]==new[5]==1
  old[1:3]=[NEW,NEW//100];write_header(c,h,fmt,old)
  for name,w,mp in [('chemical_zones',96,ZM),('vesicles',8,M),('cytosol',8,M),('spike_counters',4,M)]:
   x=vec(a,w);y=vec(b,w);out[name]=move_rows(x,y,mp);wvec(c,y)
  assert a.read()==b.read()==b''
 return out

def graph(dest):
 fmt='<Q14Ii7f';out={}
 with (PARENT/'graph.bin').open('rb') as a,(dest/'graph.bin').open('wb') as c:
  h,old=header(a,96,fmt);assert old[1]==OLD and old[4]==OLD//20 and old[5]==0;old[1]=NEW;old[4]=NEW//20;write_header(c,h,fmt,old)
  x=vec(a,8);y=np.zeros((NEW,8),np.uint8);move_rows(x,y,M);wvec(c,y)
  wvec(c,vec(a,1));r=vec(a,28);remap_index(r,0,GM);remap_index(r,4,GM);wvec(c,r)
  for i in range(4):x=vec(a,4);group_array(x);wvec(c,x)
  for k in range(old[6]):
   c.write(read_exact(a,12))
   for j in range(6):
    x=vec(a,4)
    if j<2:group_array(x)
    wvec(c,x)
  empty=struct.pack('<Q',0);total=0;j=0
  for i in range(NEW):
   if j<OLD and M[j]==i:
    x=vec(a,32);remap_syn(x);wvec(c,x);total+=len(x);j+=1
   else:c.write(empty)
  assert total==old[7] and j==OLD and a.read()==b''
 return dict(links=old[6],graph_contacts=total,reflects=len(r))

def main():
 m=json.loads((PARENT/'manifest.json').read_text());assert all(u.tr.sha(PARENT/k)==v for k,v in m['files'].items());dest=R/'expanded';dest.mkdir(exist_ok=False);f=fresh()
 report=dict(base=base(f,dest),bank_synapses=bank(f,dest),chem=chem(f,dest),graph=graph(dest));report.update(old_cells=OLD,new_cells=NEW,new_groups=len(NEW_G),old_index_mapping='i + 1000 if i>=28300 else i',new_cell_ranges=[[CUT,CUT+DELTA-1],[OLD+DELTA,NEW-1]],source_sha256=u.tr.sha(SRC),engine_sha256=u.tr.sha(ENG),parent_hashes=m['files'],files={k:u.tr.sha(dest/k) for k in u.tr.FILES});u.tr.dump(dest/'migration.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
