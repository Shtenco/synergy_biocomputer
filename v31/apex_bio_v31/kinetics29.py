"""V29-R matched receptor benchmark: same trained physical graph, independent profile calibration, no reset between successive queries. Engineered morphology roles and output transcription."""
import sys,argparse,json,time,random,ctypes as ct
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'apex_bio_v27'))
from graph27 import Graph,unique
from morph27 import NROOT,NEND,VROOT,VEND,PREFIX,PRON

def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=2801);p.add_argument('--calibrate',action='store_true');p.add_argument('--profile',type=float,nargs=10);p.add_argument('--cal-only',action='store_true');p.add_argument('--params',type=float,nargs=3,default=[2.2,6.,0.]);p.add_argument('--output',type=Path,required=True);a=p.parse_args();t=time.monotonic();groups=[]
 def bank(name,values):
  vals=list(values);ids=list(range(len(groups),len(groups)+len(vals)));groups.extend([(name,str(x)) for x in vals]);return ids
 def build(name,roots,ends,aux):
  stems=[x for rr in roots for x in rr];cls=[i for i,r in enumerate(roots) for _ in r];C=len(roots);K=len(ends[0]);es=sorted(set(x for rr in ends for x in rr));au=list(dict.fromkeys(aux));return dict(stems=stems,classes=cls,ends=ends,K=K,C=C,es=es,au=au,aux_gold=aux,source=bank(name+' concept',stems),cl=bank(name+' class',range(C)),ctx=bank(name+' context',range(K)),bind=bank(name+' binding',range(C*K)),root=bank(name+' stem',stems),end=bank(name+' suffix',es),aux=bank(name+' role',au))
 n=build('noun',NROOT,NEND,PREFIX*2);v=build('verb',VROOT,VEND,PRON);bs=[n,v];cue=bank('episode',range(12));hip=bank('hip',range(12));g=Graph(len(groups),seed=a.seed,threads=1)
 for b in bs:
  b['links']={k:g.link(src,dst,d) for k,src,dst,d in [('class',b['source'],b['cl'],1),('stem',b['source'],b['root'],3),('class_bind',b['cl'],b['bind'],1),('ctx_bind',b['ctx'],b['bind'],1),('ending',b['bind'],b['end'],4),('aux',b['ctx'],b['aux'],1)]}
  for c,ends in enumerate(b['ends']):
   for k,e in enumerate(ends):
    latent=b['bind'][c*b['K']+k];motor=b['end'][b['es'].index(e)];au=b['aux'][b['au'].index(b['aux_gold'][k])];g.teach([b['cl'][c],b['ctx'][k],latent,motor,au],[b['links'][z] for z in ['class_bind','ctx_bind','ending','aux']])
  for j,c in enumerate(b['classes']):g.teach([b['source'][j],b['cl'][c],b['root'][j]],[b['links']['class'],b['links']['stem']])
  for k in ['class','stem','ending','aux']:g.consolidate(b['links'][k],3.,0.,1)
 f=g.link(cue,hip);fast=[g.link(hip,b['source']) for b in bs];slow=[g.link(cue,b['source']) for b in bs];rng=random.Random(a.seed+1000);mapping=[tuple(rng.choice([j for j in range(len(b['stems'])) if (j%5<3)==(i<6)]) for b in bs) for i in range(12)]
 for i,rr in enumerate(mapping):g.teach([cue[i],hip[i],*[b['source'][j] for b,j in zip(bs,rr)]],[f,*fast])
 for l in [f,*fast]:g.consolidate(l,3.,0.,1)
 for l in slow:g.lib.f27_link_enable(l,0)
 for i in range(12):
  g.reset();g.lib.f27_enable(1);g.advance([cue[i]],100)
  for l in slow:assert g.lib.f27_observe(l)==0
 for l in slow:g.consolidate(l,3.,0.,1);g.lib.f27_link_enable(l,1)
 def decode(b,r,k,cnt):
  c=b['classes'][r];R=unique(cnt,b['root']);E=unique(cnt,b['end']);A=unique(cnt,b['aux']);L=unique(cnt,b['bind']);expected=b['stems'][r]+b['ends'][c][k];form=b['stems'][b['root'].index(R)]+b['es'][b['end'].index(E)] if R>=0 and E>=0 else None;aux=b['au'][b['aux'].index(A)] if A>=0 else None;return {'expected':expected,'form':form,'aux':aux,'aux_expected':b['aux_gold'][k],'binding_active':[b['bind'].index(i) for i in b['bind'] if cnt[i]>0],'binding_expected':c*b['K']+k,'strict':form==expected and aux==b['aux_gold'][k] and L==b['bind'][c*b['K']+k]}
 def probe(i,nk,vk,lead,off=(),direct=False,context=True,reset=True):
  if reset:g.reset()
  g.lib.f27_enable(1)
  for l in off:g.lib.f27_link_enable(l,0)
  q=[n['ctx'][nk],v['ctx'][vk]] if context else [];r=g.advance(q,steps=lead) if lead else np.zeros(g.n,np.float32);src=[b['source'][j] for b,j in zip(bs,mapping[i])] if direct else [cue[i]];r+=g.advance(q+src,steps=30);r+=g.advance(q,steps=30);r+=g.advance(steps=100)
  for l in off:g.lib.f27_link_enable(l,1)
  cnt=r[g.e].sum(1).astype(int);nn=decode(n,mapping[i][0],nk,cnt);vv=decode(v,mapping[i][1],vk,cnt);target=nn['aux_expected']+' '+nn['expected']+', а '+vv['aux_expected']+' '+vv['expected']+'.';pred=nn['aux']+' '+nn['form']+', а '+vv['aux']+' '+vv['form']+'.' if all(z is not None for z in [nn['aux'],nn['form'],vv['aux'],vv['form']]) else None;return dict(episode=i,nctx=nk,vctx=vk,target=target,prediction=pred,strict=nn['strict'] and vv['strict'],noun=nn,verb=vv)
 def config(gain,inh):
  for b in bs:g.consolidate(b['links']['class_bind'],gain,inh,0);g.consolidate(b['links']['ctx_bind'],0.,inh*10,0)
  assert g.lib.lex_kinetics(1,30,15,.05,.8,1.3)==0
 def score(cases,lead,off=(),direct=False,context=True):
  rows=[probe(*x,int(lead),off,direct,context) for x in cases];return dict(n=len(rows),strict=sum(x['strict'] for x in rows),text=sum(x['prediction']==x['target'] for x in rows),rows=rows)
 cal=[(i,rng.randrange(12),rng.randrange(10)) for i in range(6)];test=[(i,rng.randrange(12),rng.randrange(10)) for i in range(6,12) for _ in range(4)];out=dict(scope=__doc__,seed=a.seed,cells=g.n,groups=len(groups),mapping=mapping,calibration=[],test={})
 def write():out.update(wall_s=time.monotonic()-t,physical=g.b.summary(),contacts=g.lib.f27_contacts());a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 params=a.params
 config(*params[:2]);lead=int(params[2]);api=g.lib.receptor29;api.argtypes=[ct.c_int]+[ct.c_float]*10;api.restype=ct.c_int
 # Compare the same V28 weights and exact cases. Only the new receptor profile changes.
 # Baseline is V28 slow receptor profile; retain the matched comparison.
 profiles={'baseline':[3,75,12,8,150,30,15,.05,.8,1.3],
 'p1':[3,75,12,8,20,30,15,.05,.8,1.3],
 'p2':[3,30,12,8,40,30,15,.05,.8,1.3],
 'p3':[3,30,12,6,15,30,15,.05,.8,1.3],
 'p4':[3,20,8,8,30,15,10,.05,.5,1.3],
 'p5':[3,30,12,5,10,20,15,.05,.8,1.5],
 'p6':[3,75,12,8,30,30,15,.05,.3,1.3]}
 def apply(name,p):
  g.reset();assert g.lib.lex_kinetics(1,30,15,.05,.8,1.3)==0
  assert api(int(name!='baseline'),*p)==0
 def sequence(cases,gap):
  g.reset();rr=[]
  for i,case in enumerate(cases):
   if i:g.advance(steps=gap)
   rr.append(probe(*case,lead,slow,reset=False))
  return dict(n=len(rr),strict=sum(x['strict'] for x in rr),text=sum(x['prediction']==x['target'] for x in rr),rows=rr)
 if a.cal_only:
  for name,p in profiles.items():
   apply(name,p);r=score(cal,lead,slow);seq=sequence(cal,300);out['calibration'].append(dict(name=name,profile=p,isolated=r['strict'],continuous=seq['strict'],n=len(cal)));print(out['calibration'][-1],flush=True);write()
  out['selected']=max(out['calibration'],key=lambda z:(z['isolated']>=4,z['continuous'],z['isolated']));write();return
 if a.profile is None:raise ValueError('Provide fixed profile selected on separate calibration')
 for name,p in [('baseline',profiles['baseline']),('reconstructed',a.profile)]:
  apply(name,p);out['test'][name]={}
  for kind,off in [('fast',slow),('slow',[f,*fast])]:
   out['test'][name][kind]=score(test,lead,off);print(name,kind,out['test'][name][kind]['strict'],flush=True);write()
  for gap in [300,1000]:
   out['test'][name][f'continuous_{gap//10}ms']=sequence(test[:12],gap);print(name,gap,out['test'][name][f'continuous_{gap//10}ms']['strict'],flush=True);write()
 out['profile']=a.profile;p,w=g.export();np.savez_compressed(a.output.with_suffix('.npz'),contacts=p,weights=w,groups=np.asarray(groups),seed=a.seed,cells=g.n);write();assert out['physical']['invalid_compartment_steps']==0
 return
if __name__=='__main__':main()
