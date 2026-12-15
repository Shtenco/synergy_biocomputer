"""V45 recovery pilot on V44 native engine. Host hypothesis search and state/action
cues between physical hops. The last result ensemble directly drives words.
V26 teacher ordinal is measured from spikes, not autonomous grammar. Local test."""
import argparse,ctypes as ct,json,random,time
from pathlib import Path
import numpy as np
from bench43 import restore,bank_weights,visual,Inner,FILES,sha
from transfer45 import N,PATHS,world,apply,explore,infer
ROOT=Path(__file__).resolve().parent
WORDS=['\u043a\u043b\u044e\u0447','\u0434\u043e\u043c','\u043c\u043e\u0441\u0442','\u0441\u0430\u0434','\u0434\u0432\u0435\u0440\u044c','\u0448\u0430\u0440','\u0432\u0438\u0436\u0443','.']
def main(seed,out):
 out.mkdir(exist_ok=False,parents=True);start=time.monotonic();log=dict(scope=__doc__,seed=seed,cells=10000,worlds=[],transfer=[],speech_order=[],controls=[],retention=[])
 def save():
  log['elapsed_s']=time.monotonic()-start;(out/'result.json').write_text(json.dumps(log,ensure_ascii=False,indent=2)+'\n')
 g,meta=restore(ROOT/'parent42/final',ROOT/'parent42/parent4106.json');l=g.lib
 oldp,oldw=g.export();oldbank=bank_weights(g);nold=len(meta['links']);used=set(sum(meta['banks'].values(),[]))
 alloc=[k for k in range(0,g.groups,5) if k not in used][:74];assert len(alloc)==74
 planner=Inner(0,existing=g,allocation=alloc);used.update(alloc)
 w44=json.loads((ROOT/'provenance/v44_world.json').read_text())
 for s,a,d in w44['observations']:planner.observe(s,a,d)
 pp,pw=g.export();planner.mode([]);planner_links=set(planner.links);log['v44_allocation']=alloc;log['v44_contacts']=len(pw);save();print('restored V44 planner',len(pw),flush=True)
 l.enable31(0)
 free=iter(random.Random(seed+10).sample(sorted(set(range(g.groups))-used),g.groups-len(used)))
 def bank(n):return [next(free) for _ in range(n)]
 wb=bank(len(WORDS));worlds=[];newlinks=[]
 def mode(on):
  for k in newlinks:l.f27_link_enable(k,int(k in on))
  l.f27_enable(1)
 for wi in range(3):
  raw,perm=world(seed+wi,wi==2);obs,trace=explore(raw,seed+100+wi,'graph');qbank=bank(N*3);dest=bank(N);link=g.link(qbank,dest,3);newlinks.append(link)
  info=dict(id=wi,kind='ambiguous' if wi==2 else 'structured',raw=raw,perm=perm,observations=obs,trace=trace,baselines={m:len(explore(raw,seed+100+wi,m,len(trace))[0]) for m in ['random','visits']},recalled=[],cue_groups=qbank,dest_groups=dest,link=link);log['worlds'].append(info)
  for s,a,d in obs:g.teach([qbank[s*3+a],dest[d]],[link])
  g.consolidate(link,3.,0.,1);mode({link});recovered=[[None]*N for _ in range(3)]
  for s in range(N):
   for a in range(3):
    c=g.probe([qbank[s*3+a]],rest=60);z=[j for j,d in enumerate(dest) if c[d]>=4];pred=z[0] if len(z)==1 else None;recovered[a][s]=pred;info['recalled'].append(dict(s=s,a=a,pred=pred,expected=raw[a][s],counts=c[dest].tolist()))
  info['recovered']=recovered;worlds.append((qbank,dest,link,recovered));save();print('exploration/memory',wi,len(obs),sum(x['pred']==x['expected'] for x in info['recalled']),len(trace),flush=True)
 all_dest=sum([z[1] for z in worlds],[]);speech=[]
 for ctx in range(2):
  sums=np.zeros(3);counts=np.zeros(3)
  for state in range(N):
   for ordinal,role in enumerate([1,0,2] if ctx==0 else [0,1,2]):
    g.reset();l.f27_enable(0);group=[wb[state],wb[6],wb[7]][role];r=g.advance([group],30);n=int(np.count_nonzero(r[g.e[group]]));sums[role]+=ordinal*n;counts[role]+=n
  assert np.all(counts>0);ds=np.clip(np.floor(1+10*sums/counts+.5).astype(int),1,23).tolist();links=[g.link(all_dest,d,delay) for d,delay in zip([wb[:N],[wb[6]],[wb[7]]],ds)];newlinks.extend(links);speech.append(links)
  for qbank,dest,rel,recovered in worlds:
   for s,d in enumerate(dest):g.teach([d,wb[s],wb[6],wb[7]],links)
  for k in links:g.consolidate(k,3.,0.,1)
  log['speech_order'].append(dict(context=ctx,spike_sums=sums.tolist(),spiking_cell_counts=counts.tolist(),delays=ds,links=links));save();print('learned delays',ctx,ds,flush=True)
 def phys(wi,state,path,ctx,cut='none'):
  q,d,link,rec=worlds[wi];trace=[];events=[]
  for i,a in enumerate(path):
   if state is None:return None,trace,events
   final=i==len(path)-1;g.reset();mode(({link} if cut!='relation' else set()) | (set(speech[ctx]) if final and cut!='speech' else set()));c=np.zeros(len(d),int);wc=np.zeros(len(wb),int);first=[None]*len(wb)
   for t in range(5,(110 if final else 70)+1,5):
    s=g.advance([q[state*3+a]] if t<=30 else [],5);c+=s[g.e[d]].sum(1).astype(int)
    if final:
     wc+=s[g.e[wb]].sum(1).astype(int)
     for j,v in enumerate(wc):
      if v>=4 and first[j] is None:first[j]=t
   hits=np.flatnonzero(c>=4).tolist();nxt=hits[0] if len(hits)==1 else None;trace.append(dict(input=state,action=a,counts=c.tolist(),result=nxt));state=nxt
   if final:events=sorted([[t,j] for j,t in enumerate(first) if t is not None])
  return state,trace,events
 r=random.Random(seed+800);source=worlds[0][3];sourceperm=log['worlds'][0]['perm'];source=[source[j] for j in sourceperm]
 if any(v is None for w in worlds for rr in w[3] for v in rr):log['transfer_skipped']='ambiguous physical memory';save()
 else:
  for wi in [1,2]:
   rec=worlds[wi][3];truth=log['worlds'][wi]['raw'];truthperm=log['worlds'][wi]['perm'];support=r.sample(range(N),N//2);test=sorted(set(range(N))-set(support))
   for task in range(3):
    hidden=r.choice([x for x in PATHS if len(x)==3]);demo=[(s,apply(source,hidden,s)) for s in range(N)];paths,hyp,history,alignment=infer(source,demo,rec,support,lambda x:apply(truth,hidden,x,truthperm))
    for x in test:
     gold=apply(truth,hidden,x,truthperm);preds=set(apply(rec,p,x,m) for p,m in hyp);ctx=(task+x)%2;row=dict(world=wi,task=task,hidden=hidden,source_demo=demo,source_candidates=len(paths),support=support,test=test,calibration=history,hypotheses=len(hyp),x=x,expected=gold,v10=apply(rec,paths[0],x,alignment),unmapped=apply(rec,paths[0],x),consensus=list(sorted(preds)),context=ctx,physical=None,exact=False)
     if len(preds)==1:
      pa,pm=hyp[0];seq=[pm[k] for k in pa];y,tr,ev=phys(wi,x,seq,ctx);tokens=[j for t,j in ev];goal=[6,gold,7] if ctx==0 else [gold,6,7];row.update(program=seq,physical=y,trace=tr,events=ev,tokens=tokens,expected_tokens=goal,exact=bool(y==gold and tokens==goal and len({t for t,j in ev})==len(ev)))
     log['transfer'].append(row);save();print('heldout',wi,task,x,row['physical'],gold,row['exact'],flush=True)
  ok=next((z for z in log['transfer'] if z['exact']),None)
  if ok:
   for cut in ['relation','speech','none']:
    y,tr,ev=phys(ok['world'],ok['x'],ok['program'],ok['context'],cut);log['controls'].append(dict(cut=cut,result=y,events=ev,trace=tr,exact=y==ok['expected'] and [j for t,j in ev]==ok['expected_tokens']));save()
 mode(set());l.enable31(1)
 for case in [r['case'] for r in meta['rows'] if r['mode']=='visual'][:2]:log['retention'].append(visual(g,meta['banks'],case))
 from score43 import score
 rows=[dict(stage='test',cut='none',query=q,**planner.speak(*q)) for q in w44['queries'][:3]]
 check=score(w44,dict(rows=rows,retention=[],old_graph_exact=True,old_bank_exact=True,contacts=len(pw),physical={},observations=[],elapsed_s=0));log['planner_retention']=check['test'];log['planner_rows']=rows
 p2,w2=g.export();m=p2[:,2]<nold;pm=p2[:,2]<(max(planner_links)+1);log.update(old_graph_exact=bool(np.array_equal(oldp,p2[m]) and np.array_equal(oldw,w2[m])),planner_graph_exact=bool(np.array_equal(pp,p2[pm]) and np.array_equal(pw,w2[pm])),old_bank_exact=bool(np.array_equal(oldbank,bank_weights(g))),physical=g.b.summary(),total_graph_contacts=len(w2));np.savez_compressed(out/'contacts.npz',contacts=p2,weights=w2)
 cp=out/'checkpoint';cp.mkdir()
 for k,(f,_) in FILES.items():assert getattr(l,f)(str(cp/k).encode())==0,k
 (cp/'manifest.json').write_text(json.dumps(dict(files={k:sha(cp/k) for k in FILES},engine=sha(ROOT/'engine/deep_v42.so'),seed=seed,cells=g.n,scope='Same-ABI native checkpoint; requires rebuilding identical graph layout before loading'),indent=2)+'\n')
 log['checkpoint_saved']=True;save();print('FINAL',log['old_graph_exact'],log['planner_graph_exact'],log['old_bank_exact'],log['planner_retention'],sum(x['exact'] for x in log['transfer']),len(log['transfer']),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=45101);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.seed,a.output)
