"""Continue the original ordered V55 lexical stream on V65 with native extra links.
Native base/bridge/bank plasticity is enabled, graph learning isolated to lexical
statistics during teacher windows. Intermediate consolidations permit regression.
No full epoch claim. Immutable per-interval native snapshots and step logs.
"""
import argparse,os,time,json
from pathlib import Path
import numpy as np
import migrate62 as m
import expand69 as v65
import unify61 as u

P128=m.R.parent/'synergy_v60/indexed128/pair_000128'
def train(a):
 e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=v65.load(a.cp)[0];g=e.g;l=e.l
 mf=a.cp/'manifest.json';old=json.loads(mf.read_text());parent=a.cp if 'steps.json' in old['files'] else P128;meta=json.loads((parent/'manifest.json').read_text());assert u.tr.sha(parent/'steps.json')==meta['files']['steps.json'];e.steps=json.loads((parent/'steps.json').read_text());e.elapsed=meta['training_s'];assert len(e.steps)==old.get('cursor',128)
 for j,(z,(di,x,y)) in enumerate(zip(e.steps,e.pairs)):assert (z['index'],z['document'],z['source'],z['target'])==(j,di,e.voc[x],e.voc[y])
 assert not set(e.pre+e.post)&set(d['allocation']+d['episodes']+d['extra']);assert len(e.pre)==len(e.post)==1416
 # Freeze learned specialized cognitive weights; native global base learning
 # remains enabled under the original teacher protocol.
 p0,w0=g.export();cog=set(p.links);mask=np.isin(p0[:,2],list(cog));oldp=p0[mask].copy();oldw=w0[mask].copy()
 a.out.mkdir(parents=True,exist_ok=False);changed=set();start=len(e.steps)
 while len(e.steps)<a.stop:
  j=len(e.steps);x=e.pairs[j][1];e.teach_one();changed.add(x)
  print('PAIR',len(e.steps),e.steps[-1]['source'],e.steps[-1]['target'],e.steps[-1]['pre_spiking'],e.steps[-1]['post_spiking'],flush=True)
  if len(e.steps)%a.interval==0 or len(e.steps)==a.stop:
   for x in sorted(changed):g.consolidate(e.links[x],12.,0.,2)
   g.reset();p.mode(paths+active+inh)
   pp,ww=g.export();mask=np.isin(pp[:,2],list(cog));exact=bool(np.array_equal(oldp,pp[mask]) and np.array_equal(oldw,ww[mask]));assert exact,'cognitive contacts changed'
   cursor=len(e.steps);cp=a.out/f'pair_{cursor:06d}';hashes=u.save_native(e,cp);u.tr.dump(cp/'steps.json',e.steps);hashes['steps.json']=u.tr.sha(cp/'steps.json')
   stat=g.b.summary();doc=sum(sum(len(s)-1 for s in e.seqs[:i+1])<=cursor for i in range(len(e.seqs)))
   man=dict(old);man.update(files=hashes,engine_sha256=u.tr.sha(m.ENG),source_sha256=u.tr.sha(m.SRC),link_order=[[int(w),int(k)] for w,k in e.links.items()],terminal_link=old['terminal_link'],terminal_repeats=old['terminal_repeats'],auto_gaba_tau_ms=old.get('auto_gaba_tau_ms',20.),cursor=cursor,planned_pairs=len(e.pairs),training_s=e.elapsed,stream_sha256=e.identity['stream_sha256'],completed_documents=doc,graph_contacts=len(ww),cognitive_contacts=len(oldw),cognitive_weights_exact=exact,physical=stat,missing_teacher_spikes=sum(not s['pre_spiking'] or not s['post_spiking'] for s in e.steps),parent_manifest_sha256=u.tr.sha(mf))
   assert all(k in man for k in ('extra_cognitive_links','candidate_goal_groups','candidate_goal_training'));u.tr.dump(cp/'manifest.json',man);u.tr.atomic(a.out/'LATEST',cp.name+'\n');u.tr.dump(a.out/'progress.json',man);changed.clear();print('SAVED',cursor,'contacts',len(ww),'cognitive',len(oldw),'exact',exact,'invalid',stat['invalid_compartment_steps'],flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--cp',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--stop',type=int,required=True);a.add_argument('--interval',type=int,default=8);train(a.parse_args())
