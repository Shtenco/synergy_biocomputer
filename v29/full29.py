"""500k migration probe: causal graph learned on a small network, legacy weights
V27/V23/V24/V25/V26 reloaded and checked exactly. Frozen cognitive probes, not
full-corpus training. New graph is relocated to an unused microzone range.
"""
import argparse,ctypes as ct,json,time,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'apex_bio_v27'))
from multi24 import Circuit,winner
from concept25 import Concept
from run26 import Hier,config
from graph27 import Graph,unique,I,F
from causal29 import NAMES,ACC,GEN,GENDER,ACTORS,VERBS,PREDICATES,PROPERTIES

def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--parent-v26',type=Path,default=ROOT/'parent_v26');p.add_argument('--graph',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--threads',type=int,default=4);p.add_argument('--offset',type=int,default=20000);a=p.parse_args();start=time.monotonic();d=a.parent_v26;d25=d/'parent_v25';d24=d25/'parent_v24';n=500000
 c=Circuit(n,42,11,4,32,[(i,i+1) for i in range(10)],parent=a.base,legacy=d24/'parent_chain23.npz',threads=a.threads)
 z24=np.load(d24/'weights24_500k.npz',allow_pickle=False);w24=np.ascontiguousarray(z24['weights']);assert np.array_equal(c.ids,z24['indices']);c.lib.multi_weights(w24,1);c.lib.multi_enable(0);c.lib.chain_configure(0)
 k=Concept(n,42,a.threads,fan=48,targets=512,gain=.18,sources=4096,existing=c.b);z25=np.load(d25/'concept25_500k.npz',allow_pickle=False);s25=tuple(np.ascontiguousarray(z25[q]) for q in ['pre','weights','uses']);k.restore(s25);k.lib.concept_enable(0)
 l=Hier(n,42,a.threads,existing=c.b);z=np.load(d/'lex26_500k.npz',allow_pickle=False);params=z['params'].tolist();params[-1]=int(params[-1]);fast=z['fast'].tolist();fast[-1]=int(fast[-1]);st=np.load(d/'lex26_trainstats.npz',allow_pickle=False);l.lib.lex_stats.argtypes=[F,ct.c_int];l.lib.lex_stats.restype=ct.c_int;assert l.lib.lex_stats(np.ascontiguousarray(st['stats']),1)==0;config(l,params,fast);l.load(np.ascontiguousarray(z['w']),np.ascontiguousarray(z['d']));l.lib.lex_enable(0,0,0)
 with np.load(a.graph,allow_pickle=False) as q:contacts=np.ascontiguousarray(q['contacts']);weights=np.ascontiguousarray(q['weights']);labels=q['labels'].tolist();source_seed=int(q['seed'])
 rep=json.loads(a.report.read_text());assert rep['seed']==source_seed and rep['labels']==labels and rep['contacts']==len(weights)
 g=Graph(5*len(labels),n,42,a.threads,offset=a.offset,existing=c.b);contacts[:,:2]+=a.offset
 g.lib.graph29_import.argtypes=[ct.c_int,I,F];g.lib.graph29_import.restype=ct.c_int;assert g.lib.graph29_import(len(weights),contacts.ravel(),weights)==0
 def exact():
  pp,ww=g.export();return {'base_v27_and_chain23':c.parent_exact(),'v24':bool(np.array_equal(w24,c.weights())),'v25':bool(all(np.array_equal(x,y) for x,y in zip(k.state(),s25))),'v26':bool(all(np.array_equal(x,y) for x,y in zip(l.state(),[z['w'],z['d']]))),'v29':bool(np.array_equal(pp,contacts) and np.array_equal(ww,weights))}
 out={'scope':__doc__,'cells':n,'graph_source_seed':source_seed,'offset':a.offset,'contacts':len(weights),'initial_exact':exact(),'rows':[]};assert all(out['initial_exact'].values())
 def write():out.update(elapsed_s=time.monotonic()-start,physical=c.b.summary());a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 write();print('initial',out['initial_exact'],flush=True)
 def bank(name):return [5*i for i,row in enumerate(labels) if row[0]==name]
 cue=bank('episode');obj=bank('object');prop=bank('mechanism');act=bank('action');bind=bank('joint feature');state=bank('state');actor=bank('actor');verb=bank('verb');gender=bank('gender');predicate=bank('predicate')
 def dec(cnt,b):u=unique(cnt,b);return b.index(u) if u>=0 else None
 for mode,i,action,person in [('fast',2,0,0),('fast',2,1,0),('cut',2,0,0)]:
  g.reset();g.lib.f27_enable(1);off=[3,4,5,6,10]+([9] if mode=='cut' else [])
  for j in range(int(contacts[:,2].max())+1):g.lib.f27_link_enable(j,int(j not in off))
  r=g.advance([actor[person]],20);r+=g.advance([actor[person],act[action]],20);r+=g.advance([cue[i],actor[person],act[action]],40);r+=g.advance([actor[person],act[action]],30);r+=g.advance(steps=100)
  cnt=r[g.e].sum(1).astype(int);o,p,aa,b,s,ag,vf,gg,pf=[dec(cnt,bb) for bb in (obj,prop,act,bind,state,actor,verb,gender,predicate)];target=rep['laws'][PROPERTIES[i]][action]
  text=None if None in (o,ag,vf,pf) else f'{ACTORS[ag]} {VERBS[vf]} {GEN[o] if vf%3==2 else ACC[o]}, поэтому {NAMES[o]} {PREDICATES[pf]}.'
  expected=f'{ACTORS[person]} {VERBS[3*person+action]} {GEN[i] if action==2 else ACC[i]}, поэтому {NAMES[i]} {PREDICATES[3*GENDER[i]+target]}.'
  row={'mode':mode,'object':i,'action':action,'expected':expected,'prediction':text,'decoded':[o,p,aa,b,s,ag,vf,gg,pf],'strict':bool((o,p,aa,b,s,ag,vf,gg,pf)==(i,PROPERTIES[i],action,3*PROPERTIES[i]+action,target,person,3*person+action,GENDER[i],3*GENDER[i]+target)),'abstain':s is None};out['rows'].append(row);print('causal',row,flush=True);write()
 g.lib.f27_enable(0);c.lib.multi_enable(1);c.lib.configure(1,1);c.setlinks();c.reset();gold=[0]
 for m in z24['mappings']:gold.append(int(m[gold[-1]]))
 r=c.b.advance(c.pulse([(0,0)],partial=24,seed=242000),steps=25)+c.b.advance(steps=130);pr=[winner(x) for x in c.counts(r)];out['legacy']={'expected':gold,'prediction':pr,'correct':gold==pr};out['final_exact']=exact();assert all(out['final_exact'].values()) and c.b.summary()['invalid_compartment_steps']==0;write();print('legacy',out['legacy'],'final',out['final_exact'],flush=True)
if __name__=='__main__':main()
