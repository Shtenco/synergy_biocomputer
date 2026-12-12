"""V75: original V38 engine and single-edge learning, new graph families.
No reset in continuous inference, no intermediate cue or oracle during rollout.
Isolated queries are a separate diagnostic after the continuous stream.
Training retains the historical external observation windows/reset protocol.
"""
import argparse,ctypes as ct,json,os,random,sys,time,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=7501);p.add_argument('--auto-gain',type=float,default=0);p.add_argument('--auto-tau',type=float,default=4);p.add_argument('--tau-r',type=float,default=30);p.add_argument('--mode',type=int,default=1,choices=[1,2]);p.add_argument('--window',type=int,default=360);a=p.parse_args()
root=a.root.resolve();sys.path.insert(0,str(root/'engine'));os.environ['BIO_ENGINE']=str(root/'engine/deep_v38.so')
from graph27 import Graph
rng=random.Random(a.seed);g=Graph(500,10000,a.seed,1);l=g.lib;start=time.monotonic()
for name,args in [('configure36',[ct.c_int,ct.c_float]),('configure_chem37',[ct.c_int]),('f30_capture_pre',[ct.c_int]),('f30_observe_post',[ct.c_int,ct.c_float])]:
 f=getattr(l,name);f.argtypes=args;f.restype=None if name=='configure36' else ct.c_int
l.configure36(2,0);assert l.configure_chem37(1)==0;assert l.lex_kinetics(1,a.tau_r,15,.05,0,1.3)==0
nodes=[25*i+7 for i in range(16)];perm=nodes.copy();rng.shuffle(perm)
# The first component is a seven-edge chain. The other is a fork,
# reconvergence, directed cycle, escape branch, and disconnected singleton.
pattern=[(i,i+1) for i in range(7)]+[(8,9),(8,10),(9,11),(10,11),(11,12),(12,9),(12,13),(13,14)]
edges=[(perm[u],perm[v]) for u,v in pattern];train=edges.copy();rng.shuffle(train);link=g.link(nodes,nodes,3)
for u,v in train:
 g.reset();l.f27_enable(0);g.advance([u],30);assert l.f30_capture_pre(link)==0
 g.reset();g.advance([v],30);assert l.f30_observe_post(link,1.)==0
g.consolidate(link,3.,0.,a.mode);contacts,weights=g.export();cell_to_group={int(i):node for node in nodes for i in g.e[node]};learned=sorted({(cell_to_group[int(q[1])],cell_to_group[int(q[0])]) for q in contacts if q[2]==link and q[4]==1});print("training_edges",len(edges),"learned_edges",len(learned),"missing",sorted(set(edges)-set(learned)),"extra",sorted(set(learned)-set(edges)),flush=True)
# Order is precommitted, not chosen based on outputs. No BFS until after the spike stream.
queries=[perm[i] for i in [0,8,15,3,12,7,0,15]];rows=[]
# Adapt the existing V36 native E->I relay, local to each assembly, not a
# label- or query-dependent reset. All banks have the same inhibitory circuit.
if a.auto_gain>0:
 for name,args in [('relay29',[ct.c_int,ct.c_int,ct.c_float]),('fixed34',[ct.c_int,ct.c_int,ct.c_int,ct.c_float,ct.c_int,ct.c_int]),('mark_auto36',[ct.c_int,ct.c_float])]:
  f=getattr(l,name);f.argtypes=args;f.restype=ct.c_int
 auto=g.link(nodes,nodes,1)
 for u in nodes:
  assert l.relay29(u,auto,.4)==0
  assert l.fixed34(auto,u,u,a.auto_gain,0,1)==0
 assert l.mark_auto36(auto,a.auto_tau)==0
contacts,weights=g.export();l.f27_enable(1)
sha=lambda x: hashlib.sha256(x.tobytes()).hexdigest()
def save():
 q,w=g.export();out={'seed':a.seed,'source_sha256':hashlib.sha256((root/'engine/deep_v38.cpp').read_bytes()).hexdigest(),'cells':g.n,'nodes':nodes,'training_edges':edges,'learned_edges':learned,'window':a.window,'learning_mode':a.mode,'tau_r_ms':a.tau_r,'auto_gain':a.auto_gain,'auto_tau_ms':a.auto_tau,'queries':queries,'rows':rows,'physical':g.b.summary(),'weights_before':sha(weights),'weights_after':sha(w),'elapsed_s':time.monotonic()-start};a.output.write_text(json.dumps(out,indent=2)+'\n')
def run(u,mode):
 if mode=='isolated':g.reset()
 counts=np.zeros(len(nodes),int);onsets=[None]*len(nodes);t0=g.b.summary()['simulated_ms']
 for t in range(10,a.window+1,10):
  sp=g.advance([u] if t<=30 else [],10);counts+=sp[g.e[nodes]].sum(1).astype(int)
  for j,x in enumerate(counts):
   if x>=4 and onsets[j] is None:onsets[j]=t
 row=dict(mode=mode,cue=u,actual=[v for v,c in zip(nodes,counts) if c>=4 and v!=u],counts=counts.tolist(),onsets=onsets,t0=t0,t1=g.b.summary()['simulated_ms']);rows.append(row);save();print(mode,u,row['actual'],flush=True)
# Idle settling is physical simulated time, not a state reset.
g.advance([],180);save()
for mode in ('continuous','isolated'):
 for u in queries:run(u,mode)
