"""V61 bounded unified-state pilot. Reconstructed V59-R, not original archive.
Uses one physical solver and native state, with reserved unused lexical input
assemblies. Host sets experimental phase and cues, not intermediate answers.
"""
import sys,os,json,random,time,ctypes as ct,hashlib,struct,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
V60=Path(os.getenv('SYNERGY_V60',str(ROOT.parent/'synergy_v60')))
L=V60/'lexical'; C=V60/'context_indexed'; CP=V60/'indexed128'
sys.path[:0]=[str(L),str(C),str(L/'engine')]
import train55 as tr
from inner35 import Inner,WORDS,oracle
ENGINE=L/'engine/deep_v57_index.so'; SOURCE=L/'engine/deep_v57_index.cpp'
os.environ['BIO_ENGINE']=str(ENGINE)
SEED=53411; WORLD=58111

def setup(restore=True):
 e=tr.Experiment(SEED,4);e.identity.update(engine_sha256=tr.sha(ENGINE),source_sha256=tr.sha(SOURCE),engine_variant='indexed')
 if restore:return e,e.restore(CP)
 return e,None

def link_bytes(path):
 with open(path,'rb') as f:
  h=struct.unpack('<Q14Ii7f',f.read(96));assert h[0]==0x42494f3337475241
  links=h[6]
  def vec(size):
   k=struct.unpack('<Q',f.read(8))[0];assert k<10000000;v=f.read(k*size);assert len(v)==k*size;return struct.pack('<Q',k)+v
  vec(8);vec(1);vec(28)
  for _ in range(4):vec(4)
  return [hashlib.sha256(f.read(12)+b''.join(vec(4) for _ in range(6))).hexdigest() for _ in range(links)]

def lexical(e,keys):
 g=e.g;l=e.l;rows=[]
 for u in keys:
  g.reset();l.f27_enable(1);r=g.advance([e.pre[u]],30)+g.advance(steps=50);c=r[g.e[e.post]].sum(1).astype(int);hits=np.flatnonzero(c>=4).tolist()
  rows.append(dict(source=e.voc[u],hits=[e.voc[v] for v in hits],counts=[int(c[v]) for v in hits]))
 return rows

def make(e,d,restore=False):
 g=e.g;l=e.l;alloc=d['allocation'];mem=d['episodes'];extra=d['extra']
 if restore:g.teach=lambda *a,**k:None;g.consolidate=lambda *a,**k:None
 p=Inner(WORLD,existing=g,allocation=alloc)
 mg=g.link(mem,p.state,3);ms=g.link(mem,p.goalcue,1);memory=[mg,ms];p.links.extend(memory)
 phase=[];period=int(e.post[e.ix['.']]);my,goalword,eos=extra[:3];hold=extra[3:8];outgoal=extra[8:13]
 def new(src,dst,delay=1):
  k=g.link([int(x) for x in src],[int(x) for x in dst],delay);p.links.append(k);return k
 def fixed(k,s,d,w,ex=1,delay=1):assert l.fixed34(k,int(s),int(d),w,ex,delay)==0
 for w in p.word[4:]:
  k=new([w],[period],18);fixed(k,w,period,3.,1,18);phase.append(k)
 for s,t in [(period,my),(my,goalword)]:
  k=new([s],[t],18);fixed(k,s,t,3.,1,18);phase.append(k)
 for z in range(5):
  k=new([p.goalcue[z]],[hold[z]],3);fixed(k,p.goalcue[z],hold[z],3.,1,3);phase.append(k)
  k=new([hold[z]],[hold[z]],18);fixed(k,hold[z],hold[z],1.4,1,18);phase.append(k)
  k=new([hold[z],goalword],[outgoal[z]],3);fixed(k,hold[z],outgoal[z],.9,1,3);fixed(k,goalword,outgoal[z],1.8,1,3);phase.append(k)
  k=new([outgoal[z]],[eos],18);fixed(k,outgoal[z],eos,3.,1,18);phase.append(k)
 quench=new([period],p.selected.ravel());assert l.relay29(period,quench,.4)==0
 for j in p.selected.ravel():fixed(quench,period,j,36.,0,1)
 l.mark_auto36.argtypes=[ct.c_int,ct.c_float];l.mark_auto36.restype=ct.c_int;assert l.mark_auto36(quench,20.)==0
 paths=p.bm+p.select+p.gate+p.goalstop+p.compete+p.rehearse+p.fwd+p.wordpaths+memory
 return p,memory,phase,[quench],paths,period,[my,goalword,eos],hold,outgoal

def save_native(e,dir):
 dir.mkdir(parents=True,exist_ok=False)
 for name,(fn,_) in tr.FILES.items():tr.check(getattr(e.l,fn)(os.fsencode(dir/name)),fn)
 return {name:tr.sha(dir/name) for name in tr.FILES}

def world():
 r=random.Random(WORLD+30);s=r.sample(range(5),5);a=r.randrange(2);edges={(s[0],a):s[1],(s[0],1-a):s[2],(s[1],a):s[3],(s[2],1-a):s[4]};return s,edges,[s[3],s[4],s[3],s[4]]

def train(out):
 start=time.perf_counter();out.mkdir(parents=True,exist_ok=False);e,parent=setup();g=e.g;l=e.l
 trained=set(u for _,u,v in e.pairs[:len(e.steps)]);used=set(e.pre[u] for u in trained)|set(e.post[v] for _,u,v in e.pairs[:len(e.steps)])
 free=[k for k in e.pre if k not in used];random.Random(61999).shuffle(free);chosen=[];zones={k//5 for k in used}
 for k in free:
  if k//5 not in zones:chosen.append(k);zones.add(k//5)
  if len(chosen)==91:break
 assert len(chosen)==91 and not set(chosen)&used and not set(chosen)&set(e.post)
 collision=next(i for i,(_,u,v) in enumerate(e.pairs[len(e.steps):],len(e.steps)) if e.pre[u] in chosen)
 from collections import defaultdict
 targets=defaultdict(set)
 for _,u,v in e.pairs[:len(e.steps)]:targets[u].add(v)
 keys=[u for u in e.links if len(targets[u])==1 and e.voc[u] not in ('.',',')][:4]
 old_graph=link_bytes(parent/'graph.bin');assert len(old_graph)==len(e.links),(len(old_graph),len(e.links))
 F=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');l.weights31.argtypes=[F,ct.c_int];l.weights31.restype=ct.c_int;bc=np.zeros(5,np.uint64);l.counts31(bc);oldbank=np.empty(int(bc[1]),np.float32);assert l.weights31(oldbank,0)==0
 oldbase=g.b.local();oldbridge=g.b.bridge()
 for k in e.links.values():g.consolidate(k,12.,0.,2)
 oldp,oldw=g.export();print('LEXICAL CONTACTS',len(oldw),'reserve',len(chosen),'collision',collision,flush=True)
 pre=lexical(e,keys);print('LEXICAL BEFORE',pre,flush=True)
 d=dict(allocation=chosen[:74],episodes=chosen[74:78],extra=chosen[78:],reserved_words=[e.voc[e.pre.index(k)] for k in chosen],next_collision_pair=collision,lexical_link_order=list(e.links),probe_ids=keys,world_seed=WORLD,parent_manifest_sha256=tr.sha(parent/'manifest.json'),parent_cursor=len(e.steps))
 tr.dump(out/'allocation.json',d)
 p,memory,phase,inhibit,paths,period,w2,hold,outgoal=make(e,d)
 print('STRUCTURE BUILT',len(g.export()[1]),'elapsed',time.perf_counter()-start,flush=True)
 # Commit structure before transition/episode observations.
 g.reset();p.mode(paths);cp=out/'checkpoint';hashes=save_native(e,cp)
 pp,pw=g.export();mask=pp[:,2]<len(e.links);bank=np.empty_like(oldbank);assert l.weights31(bank,0)==0
 new_graph=link_bytes(cp/'graph.bin');summary=dict(scope=__doc__,stage='structure',parent_cursor=len(e.steps),cells=g.n,compartments=8*g.n,lexical_before=pre,lexical_statistics_equal=sum(x==y for x,y in zip(old_graph,new_graph)),lexical_statistics_total=len(old_graph),lexical_contacts_exact=bool(np.array_equal(oldp,pp[mask]) and np.array_equal(oldw,pw[mask])),base_weights_exact=bool(np.array_equal(oldbase,g.b.local())),bridge_weights_exact=bool(np.array_equal(oldbridge,g.b.bridge())),bank_weights_exact=bool(np.array_equal(oldbank,bank)),total_graph_contacts=len(pw),cognitive_contacts=int(np.count_nonzero(~mask)),physical=g.b.summary(),checkpoint=hashes,elapsed=time.perf_counter()-start,temporary_collision_pair=collision)
 tr.dump(out/'summary.json',summary);tr.dump(cp/'manifest.json',dict(files=hashes,allocation_sha256=tr.sha(out/'allocation.json'),summary_sha256=tr.sha(out/'summary.json'),engine_sha256=tr.sha(ENGINE),source_sha256=tr.sha(SOURCE)));print('STRUCTURE FINAL',summary,flush=True)

def load(out):
 d=json.loads((out/'allocation.json').read_text());cp=out/'checkpoint';m=json.loads((cp/'manifest.json').read_text());assert all(tr.sha(cp/k)==v for k,v in m['files'].items());assert tr.sha(out/'allocation.json')==m['allocation_sha256'];assert tr.sha(ENGINE)==m['engine_sha256'] and tr.sha(SOURCE)==m['source_sha256']
 e,_=setup(False)
 for u in d['lexical_link_order']:e.link(u)
 teach=e.g.teach;consolidate=e.g.consolidate
 p,memory,phase,inhibit,paths,period,w2,hold,outgoal=make(e,d,True)
 e.g.teach=teach;e.g.consolidate=consolidate
 # Relay on memory was added after training, but load_graph replaces all edges.
 for name,(_,fn) in tr.FILES.items():tr.check(getattr(e.l,fn)(os.fsencode(cp/name)),fn)
 return e,d,p,memory,phase,inhibit,paths,period,w2,hold,outgoal

def learn(parent,out):
 import shutil
 out.mkdir(parents=True,exist_ok=False);shutil.copy(parent/'allocation.json',out/'allocation.json')
 e,d,p,memory,phase,inhibit,paths,period,w2,hold,outgoal=load(parent);g=e.g;l=e.l;s,edges,goals=world();obs=[]
 oldp,oldw=g.export();mask0=oldp[:,2]<len(d['lexical_link_order']);oldbase=g.b.local();oldbridge=g.b.bridge()
 for (u,a),v in edges.items():
  z=p.observe(u,a,v);obs.append(dict(source=u,action=a,target=v,**z));print('OBSERVE',obs[-1],flush=True)
 for i,z in enumerate(goals):g.teach([d['episodes'][i],int(p.state[z]),int(p.goalcue[z])],memory)
 for k in memory:g.consolidate(k,3.,0.,1)
 for x in p.goalcue:assert l.relay29(int(x),memory[1],.4)==0
 g.reset();p.mode(paths+phase+inhibit);cp=out/'checkpoint';hashes=save_native(e,cp)
 pp,pw=g.export();mask=pp[:,2]<len(d['lexical_link_order']);h0=link_bytes(parent/'checkpoint/graph.bin');h1=link_bytes(cp/'graph.bin');n=len(d['lexical_link_order']);summary=dict(stage='learned',parent_cursor=d['parent_cursor'],cells=g.n,compartments=8*g.n,edges=[[u,a,v] for (u,a),v in edges.items()],goals=goals,observations=obs,lexical_statistics_equal=sum(x==y for x,y in zip(h0[:n],h1[:n])),lexical_statistics_total=n,lexical_contacts_exact=bool(np.array_equal(oldp[mask0],pp[mask]) and np.array_equal(oldw[mask0],pw[mask])),base_weights_exact=bool(np.array_equal(oldbase,g.b.local())),bridge_weights_exact=bool(np.array_equal(oldbridge,g.b.bridge())),total_graph_contacts=len(pw),cognitive_contacts=int(np.count_nonzero(~mask)),physical=g.b.summary(),checkpoint=hashes)
 tr.dump(out/'summary.json',summary);tr.dump(cp/'manifest.json',dict(files=hashes,allocation_sha256=tr.sha(out/'allocation.json'),summary_sha256=tr.sha(out/'summary.json'),engine_sha256=tr.sha(ENGINE),source_sha256=tr.sha(SOURCE)));print('LEARN FINAL',summary,flush=True)


def test(out,mode):
 e,d,p,memory,phase,inhibit,paths,period,w2,hold,outgoal=load(out);g=e.g;l=e.l
 s,edges,goals=world();cases=[(0,s[0]),(1,s[0]),(0,s[1]),(1,s[2])];rows=[]
 for i,u in (cases if mode=='one' else cases[:2]):
  g.reset();p.mode(paths+(phase+inhibit if mode=='two' else phase if mode=='no_quench' else []));banks=[p.goalcue,p.selected.ravel(),p.pred,p.word,np.array([period,*w2,*outgoal]),np.array(hold)];cs=[np.zeros(len(b),int) for b in banks];first=[[None]*len(b) for b in banks];traces=[]
  for step in range(5,(240 if mode=='one' else 360)+1,5):
   cue=([d['episodes'][i]] if step<=95 else [])+([int(p.current[u])] if step<=120 else [])
   rr=g.advance(cue,5);trace=[]
   for j,b in enumerate(banks):
    cc=p.counts(rr,b);cs[j]+=cc;trace.append(cc.tolist())
    for k,v in enumerate(cs[j]):
     if v>=4 and first[j][k] is None:first[j][k]=step
   traces.append([step,*trace])
  hits,sel,pred=[np.flatnonzero(c>=4).tolist() for c in cs[:3]];events=sorted([t,j] for j,t in enumerate(first[3]) if t is not None);ev2=sorted([t,j] for j,t in enumerate(first[4]) if t is not None);gold=oracle(edges,u,goals[i]);exp=[0,1+gold[0],3,4+edges[u,gold[0]]];exact=[j for t,j in events]==exp and hits==[goals[i]] and sel==[2*u+gold[0]] and pred==[edges[u,gold[0]]]
  boundary=first[4][0];late=[(trc[0],j,c) for trc in traces if boundary is not None and trc[0]>boundary+10 for j,c in enumerate(trc[2]) if c];exp2=[0,1,2,4+goals[i],3];exact2=bool(exact and [j for _,j in ev2]==exp2 and events[-1][0]<ev2[0][0]);row=dict(mode=mode,episode=i,current=u,goal=goals[i],goal_hits=hits,selected=sel,predicted=pred,events=events,events2=ev2,expected=exp,expected2=exp2,one_exact=bool(exact),two_exact=exact2,late_selectors=late,hold_hits=np.flatnonzero(cs[5]>=4).tolist(),trace=traces);rows.append(row);tr.dump(out/(mode+'.json'),dict(rows=rows,physical=g.b.summary()));print('PROBE',mode,i,u,'goal',hits,'sel',sel,'pred',pred,'words',events,'clause',ev2,'hold',row['hold_hits'],'late',len(late),'exact',exact,exact2,flush=True)

def roundtrip(out):
 e,*_=load(out);hashes=save_native(e,out/'roundtrip');expected=json.loads((out/'checkpoint/manifest.json').read_text())['files'];r={k:v==expected[k] for k,v in hashes.items()};tr.dump(out/'roundtrip.json',r);print(r,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['train','learn','one','two','no_quench','roundtrip']);a.add_argument('--out',type=Path,required=True);a.add_argument('--parent',type=Path);q=a.parse_args();train(q.out) if q.mode=='train' else learn(q.parent,q.out) if q.mode=='learn' else roundtrip(q.out) if q.mode=='roundtrip' else test(q.out,q.mode)
