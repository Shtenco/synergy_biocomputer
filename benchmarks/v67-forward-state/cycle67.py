"""V67 forward state-handoff candidate. Unlike V66, replay starts from the first
predicted intermediate position and preserves the initial terminal objective.
Route-specific wiring is engineered, not learned general state transfer.
The host never injects a second position/goal. Preserve original graph contacts.
"""
import argparse,json,shutil
from pathlib import Path
from collections import Counter
import numpy as np
import restore65 as r
import unify61 as u

LABELS=(0,2)
# V65 labels identify the first predicted intermediate (1 or 3).
# Preserve the original branch objective instead of the V65 alternative goal.
ROUTES={0:(1,2),2:(3,0)}
def build(a):
 x,man=r.load(a.cp);e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=x;g=e.g;l=e.l
 bank=man['candidate_goal_groups'];used=set(e.pre+e.post+d['allocation']+d['episodes']+d['extra']);_,_,_,links=r.r.parse_graph(a.cp/'graph.bin')
 for s,t,_ in links:used.update(s);used.update(t)
 spare=sorted(set(range(g.groups))-used);assert len(spare)>=6
 relays=np.array(spare[-6:],np.int32).reshape(2,3);added=[]
 def link(src,dst,delay=3):
  k=g.link(list(map(int,src)),list(map(int,dst)),delay);p.links.append(k);added.append(k);return k
 def fixed(k,s,d,w,ex=1,delay=3):assert l.fixed34(k,int(s),int(d),w,ex,delay)==0
 pp,ww=g.export();eos=w2[2];release=link([eos,*[bank[z] for z in LABELS]],relays[:,0],3)
 delaylinks=[];feedback=[]
 for z,(b,c,h) in zip(LABELS,relays):
  fixed(release,bank[z],b,a.context,1,3);fixed(release,eos,b,a.eos,1,3)
  k=link([b],[c],23);fixed(k,b,c,a.relay,1,23);delaylinks.append(k)
  k=link([c],[h],23);fixed(k,c,h,a.relay,1,23);delaylinks.append(k)
  pos,target=ROUTES[z]
  k=link([h],[p.state[target],p.goalcue[target],p.current[pos]],23);feedback.append(k)
  for dst in (p.state[target],p.goalcue[target],p.current[pos]):fixed(k,h,dst,a.feedback,1,23)
 p1,w1=g.export();key=lambda p,w:Counter(tuple(x)+(int(y),) for x,y in zip(p,w.view(np.uint32)));assert not key(pp,ww)-key(p1,w1)
 p.mode(paths+active+inh+added)
 cp=a.out/'checkpoint';h=u.save_native(e,cp);shutil.copy2(a.cp/'steps.json',cp/'steps.json');h['steps.json']=u.tr.sha(cp/'steps.json');assert all(h[n]==man['files'][n] for n in ['base.bin','chem.bin','bank.bin','steps.json'])
 man.update(files=h,extra_cognitive_links=man['extra_cognitive_links']+added,cycle67_links=added,cycle67_release_link=release,cycle67_delay_links=delaylinks,cycle67_feedback_links=feedback,cycle67_relays=relays.tolist(),cycle67_routes=ROUTES,cycle67_params=[a.context,a.eos,a.relay,a.feedback],graph_contacts=len(w1),cognitive_contacts=man['cognitive_contacts']+len(w1)-len(ww),parent_manifest_sha256=u.tr.sha(a.cp/'manifest.json'))
 u.tr.dump(cp/'manifest.json',man);print('BUILT',relays.tolist(),len(w1)-len(ww),flush=True)
 return x,man

def trial(a,x,man):
 e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=x;g=e.g
 added=man['cycle67_links'];active=list(dict.fromkeys(active+added));cut=set(man['cycle67_feedback_links'] if a.cut=='feedback' else [man['cycle67_release_link']] if a.cut=='release' else [])
 bank=np.array(man['candidate_goal_groups'],np.int32);relays=np.array(man['cycle67_relays'],np.int32)
 banks={'current':p.current,'goal':p.goalcue,'selected':p.selected.ravel(),'pred':p.pred,'word':p.word,'phrase2':np.array([period,*w2,*outgoal]),'candidate':bank,'relay':relays.ravel()}
 s,edges,goals=u.world();cases=[(0,s[0]),(1,s[0]),(2,s[1]),(3,s[2])]
 rows=[]
 for i,c in cases[a.start:a.stop]:
  g.reset();p.mode(paths+[k for k in active if k not in cut]+inh);trace=[]
  for step in range(5,a.steps+1,5):
   rr=g.advance([d['episodes'][i],int(p.current[c])] if step<=30 else [],5)
   trace.append({'step':step,**{n:p.counts(rr,b).tolist() for n,b in banks.items()}})
  row={'episode':i,'current':c,'trace':trace};rows.append(row)
  u.tr.dump(a.out/'result.json',dict(scope=__doc__,cut=a.cut,parameters=man['cycle67_params'],rows=rows,physical=g.b.summary()))
  print('CASE',i,c,flush=True)
  for n in ('current','goal','selected','pred','word','phrase2','candidate','relay'):
   cts=np.array([z[n] for z in trace]);first=[]
   for j in range(cts.shape[1]):
    hits=np.where(cts[:,j]>0)[0];bins=[(int(k+1)*5,int(cts[k,j])) for k in hits];clusters=[]
    for t,v in bins:
     if not clusters or t-clusters[-1][1]>30:clusters.append([t,t,v])
     else:clusters[-1][1]=t;clusters[-1][2]+=v
    if clusters:first.append([j,clusters])
   print(n,first,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--restore',action='store_true');p.add_argument('--context',type=float,default=.1);p.add_argument('--eos',type=float,default=.55);p.add_argument('--relay',type=float,default=3.);p.add_argument('--feedback',type=float,default=3.);p.add_argument('--cut',choices=['none','feedback','release'],default='none');p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=2);p.add_argument('--steps',type=int,default=900);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);x,man=r.load(a.cp) if a.restore else build(a);trial(a,x,man)
