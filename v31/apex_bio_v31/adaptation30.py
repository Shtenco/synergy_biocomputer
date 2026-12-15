"""V30 recovery branch from byte-verified V28, NOT the unavailable V29 source.
Physical episodic recall, cortical replay, factor conjunction and learned outcome.
Engineered concept groups and input context; no symbolic outcome computation or
intermediate host routing at inference. Text is a fixed diagnostic verbalizer.
"""
import argparse, json, random, time, sys, itertools, ctypes as ct
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'apex_bio_v27'))
from graph27 import Graph,unique

NAMES=['ящик','шкаф','контейнер','ларец','сейф','сундук','люк','замок']
ACTIONS=['толкнули','потянули','повернули ручку']
STATES=['открыт','закрыт','заблокирован']
MECHANISMS=['первого типа','второго типа','неизученного типа']
PROPERTIES=[0,1,0,1,0,1,2,2]

def experiment(seed,output, gain=2.2, veto=60., cells=None,quick=False):
 t=time.monotonic(); rng=random.Random(seed+12501); labels=[]
 def bank(name,vals):
  ids=[]
  for v in vals: ids.append(5*len(labels)); labels.append((name,str(v)))
  return ids
 cue=bank('episode',range(len(NAMES))); hip=bank('hippocampus',range(len(NAMES))); obj=bank('object',NAMES); prop=bank('mechanism',MECHANISMS); act=bank('action',ACTIONS); bind=bank('joint feature',range(9)); state=bank('state',STATES)
 n=cells or max(2000,((100*len(labels)+199)//200)*200)
 g=Graph(5*len(labels),n,seed,1)
 assert n>=100*len(labels)
 # The environment chooses hidden outcomes; training receives only observations.
 laws=[]
 for i in range(2):
  p=list(range(3));rng.shuffle(p);laws.append(p)
 if laws[0]==laws[1]:laws[1]=laws[1][1:]+laws[1][:1]
 newlaw=list(range(3));rng.shuffle(newlaw);laws.append(newlaw);known={(p,a) for p in range(2) for a in range(3)}
 f=g.link(cue,hip); fo=g.link(hip,obj); fp=g.link(hip,prop)
 so=g.link(cue,obj);sp=g.link(cue,prop)
 ctrl_o=g.link(cue,obj);ctrl_p=g.link(cue,prop)
 cp=g.link(prop,bind);ca=g.link(act,bind);pred=g.link(bind,state,3);late_pred=g.link(bind,state,3)
 links=list(range(late_pred+1))
 for name,args in [("f30_capture_pre",[ct.c_int]),("f30_observe_post",[ct.c_int,ct.c_float])]:
  fptr=getattr(g.lib,name);fptr.argtypes=args;fptr.restype=ct.c_int
 def enable(off):
  for l in links:g.lib.f27_link_enable(l,int(l not in off))
 def only(ls):enable([l for l in links if l not in ls])
 # Learn episodic identities and mechanism labels; no action outcome shown.
 for i,p in enumerate(PROPERTIES):g.teach([cue[i],hip[i],obj[i],prop[p]],[f,fo,fp])
 for l in [f,fo,fp]:g.consolidate(l,3.,0.,1)
 # Generic conjunction feature pretraining, not a supplied law or result.
 for p,a in itertools.product(range(3),range(3)):
  g.teach([prop[p],act[a],bind[3*p+a]],[cp,ca])
 g.consolidate(cp,gain,6.,0);g.consolidate(ca,0.,veto,0)
 # Consolidate old episodes via physical replay; never stimulate target on replay.
 only([f,fo,fp]);g.lib.f27_enable(1)
 for i in range(len(NAMES)):
  g.reset();g.advance([cue[i]],100)
  for l in [so,sp]:assert g.lib.f27_observe(l)==0
  g.reset();enable(links);g.advance([cue[i]],100)
  for l in [ctrl_o,ctrl_p]:assert g.lib.f27_observe(l)==0
  only([f,fo,fp])
 for l in [so,sp,ctrl_o,ctrl_p]:g.consolidate(l,3.,0.,1)
 # Outcome training exclusively on object 0 and object 1, with physical cue and
 # action input. No direct intermediate feature or mechanism clamping.
 training=[]
 only([f,fo,fp,cp,ca]);g.lib.f27_enable(1)
 for i,a in itertools.product(range(2),range(3)):
  g.reset();r=g.advance([act[a]],20);r+=g.advance([cue[i],act[a]],50)
  b=r[g.e].sum(1).astype(int);assert g.lib.f30_capture_pre(pred)==0;target=laws[PROPERTIES[i]][a]
  # Outcome arrives as an observation from the environment (teacher current).
  # Hold the original cue and action as well. The conjunction stays physical.
  r2=g.advance([cue[i],act[a],state[target]],40)
  assert g.lib.f30_observe_post(pred,0.9)==0
  assert g.lib.f27_observe(late_pred)==0
  training.append({'object':i,'action':a,'expected_binding':3*PROPERTIES[i]+a,'binding_before_outcome':[j for j,z in enumerate(bind) if b[z]>0],'binding_during_outcome':[j for j,z in enumerate(bind) if r2[g.e[z]].sum()>0],'target':target})
 g.consolidate(pred,3.,0.,1);g.consolidate(late_pred,3.,0.,1)
 def decode(cnt,bs):
  u=unique(cnt,bs);return bs.index(u) if u>=0 else None
 def query(i,a,mode,reset=True,gap=0):
  if reset:g.reset()
  elif gap:g.advance(steps=gap)
  enable(modes[mode]);g.lib.f27_enable(1)
  r=g.advance([act[a]],20);r+=g.advance([cue[i],act[a]],40);r+=g.advance([act[a]],30);r+=g.advance(steps=100)
  cnt=r[g.e].sum(1).astype(int);o=decode(cnt,obj);p=decode(cnt,prop);b=decode(cnt,bind);s=decode(cnt,state);aa=decode(cnt,act)
  target=laws[PROPERTIES[i]][a] if (PROPERTIES[i],a) in known else None
  strict=(o==i and p==PROPERTIES[i] and aa==a and b==3*PROPERTIES[i]+a and s==target)
  # Separate no-evidence abstention (not correctness of a guessed answer).
  text=None
  if None not in (o,p,aa):
   if s is None:text=f'Объект — {NAMES[o]}. Действие: {ACTIONS[aa]}. Надёжный прогноз не сформирован.'
   else:text=f'{NAMES[o].capitalize()} {STATES[s]} после того, как его {ACTIONS[aa]}. Механизм {MECHANISMS[p]}.'
  return dict(object=i,action=a,expected_state=target,decoded_object=o,decoded_property=p,decoded_action=aa,decoded_binding=b,decoded_state=s,active_states=[j for j,z in enumerate(state) if cnt[z]>0],strict=bool(strict),outcome_correct=bool(target is not None and s==target),abstain=s is None,text=text)
 modes={'fast':[so,sp,ctrl_o,ctrl_p],'consolidated':[f,fo,fp,ctrl_o,ctrl_p],'no_memory':[f,fo,fp,so,sp,ctrl_o,ctrl_p],'no_causal':[so,sp,ctrl_o,ctrl_p,pred],'no_property':[fp,so,sp,ctrl_o,ctrl_p],'no_binding':[so,sp,ctrl_o,ctrl_p,cp,ca],'replay_control':[f,fo,fp,so,sp]}
 modes={k:v+[late_pred] for k,v in modes.items()};modes['no_eligibility']=[so,sp,ctrl_o,ctrl_p,pred]
 test=list(itertools.product(range(2,6),range(3)));rng.shuffle(test)
 out={'scope':__doc__+' Sequential acquisition of a third unknown law on object 6, transfer to object 7.','seed':seed,'cells':n,'labels':labels,'laws':laws,'properties':PROPERTIES,'parameters':{'gain':gain,'veto':veto},'training':training,'cases':test,'tests':{}}
 def run(name,cases,continuous=False,gap=300,mode=None):
  rr=[query(i,a,mode or name,reset=(not continuous or j==0),gap=gap) for j,(i,a) in enumerate(cases)]
  result={'n':len(rr),'strict':sum(x['strict'] for x in rr),'outcome_correct':sum(x['outcome_correct'] for x in rr),'abstain':sum(x['abstain'] for x in rr),'rows':rr};out['tests'][name]=result
  print(seed,name,{k:v for k,v in result.items() if k!='rows'},flush=True)
  out['physical']=g.b.summary();out['wall_s']=time.monotonic()-t;output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 # Test the unobserved object of the new mechanism; unknown action outcomes
 # must remain unassigned. The law is hidden from query inference.
 newcases=[(7,a) for a in range(3)]
 run('initial_old',test,mode='fast');run('initial_unknown',newcases,mode='fast')
 p0,w0=g.export();old_edges={tuple(row):float(w) for row,w in zip(p0,w0)}
 out['adaptation']=[]
 for a in range(3):
  only([f,fo,fp,cp,ca]);g.lib.f27_enable(1)
  g.reset();g.advance([act[a]],20);g.advance([cue[6],act[a]],50)
  assert g.lib.f30_capture_pre(pred)==0
  target=laws[2][a];g.advance([cue[6],act[a],state[target]],40)
  assert g.lib.f30_observe_post(pred,0.9)==0;g.consolidate(pred,3.,0.,1);known.add((2,a))
  pp,ww=g.export();now={tuple(row):float(w) for row,w in zip(pp,ww)}
  retained=all(now.get(k)==v for k,v in old_edges.items())
  out['adaptation'].append({'observation':a,'outcome':target,'retained_previous_contacts':retained,'old_contact_count':len(old_edges),'total_contacts':len(ww)})
  run('new_after_'+str(a+1),newcases,mode='fast')
 run('retained_old',test,mode='fast');run('new_consolidated',newcases,mode='consolidated')
 run('continuous_mixed',[(2,0),(7,1),(4,2),(7,0),(3,1),(7,2)],continuous=True,gap=300,mode='fast')
 p,w=g.export();out['contacts']=len(w);out['nonzero']=int(np.count_nonzero(w));out['physical']=g.b.summary();out['wall_s']=time.monotonic()-t;output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');np.savez_compressed(output.with_suffix('.npz'),contacts=p,weights=w,labels=np.asarray(labels),seed=seed,cells=n)
 assert out['physical']['invalid_compartment_steps']==0
 return out
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=3001);ap.add_argument('--gain',type=float,default=2.2);ap.add_argument('--veto',type=float,default=60.);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--quick',action='store_true');a=ap.parse_args();experiment(a.seed,a.output,a.gain,a.veto,quick=a.quick)
