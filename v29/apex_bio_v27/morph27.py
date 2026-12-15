"""Factored morphological acquisition in the same 8-compartment physical solver.
Grammar contexts and teacher allocations are engineered, not discovered. The
root is introduced once via a conceptual cue and its declension/conjugation
class; no inflected novel stem is shown. Inference uses physical paths only;
text transcribes unique motor stem/ending and role ensembles, with explicit
orthographic concatenation. No lookup of a correctly inflected novel form.
"""
import argparse,json,time,random
from pathlib import Path
import numpy as np
from graph27 import Graph,unique
ROOT=Path(__file__).resolve().parent
NROOT=[['стол','шкаф','мост','шар','пруд'],['ламп','ваз','карт','лент','роз'],['дел','слов','мест','болот','зеркал']]
# Nominative, genitive, dative, accusative, instrumental, prepositional;
# singular then plural. Regular hard-stem inanimate examples only.
NEND=[['','а','у','','ом','е','ы','ов','ам','ы','ами','ах'],['а','ы','е','у','ой','е','ы','','ам','ы','ами','ах'],['о','а','у','о','ом','е','а','','ам','а','ами','ах']]
VROOT=[['чита','игра','гуля','лета','мечта'],['говор','дар','хран','звон','твор']]
# Present 1/2/3 singular and plural, then past m/f/n/pl.
VEND=[['ю','ешь','ет','ем','ете','ют','л','ла','ло','ли'],['ю','ишь','ит','им','ите','ят','ил','ила','ило','или']]
NCASE=['именительный','родительный','дательный','винительный','творительный','предложный']
PREFIX=['есть','нет','подойди к','вижу','любуюсь','думаю о']
PRON=['я','ты','он','мы','вы','они','он','она','оно','они']

def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=271);p.add_argument('--threads',type=int,default=1);p.add_argument('--output',type=Path,default=ROOT/'morph27.json');p.add_argument('--save',type=Path,default=ROOT/'morph27.npz');p.add_argument('--short',action='store_true');p.add_argument('--fixed-gain',type=float);p.add_argument('--memory',action='store_true');a=p.parse_args();start=time.monotonic();groups=[]
 def bank(name,labels):
  labels=list(labels);ids=list(range(len(groups),len(groups)+len(labels)));groups.extend((name,str(x)) for x in labels);return ids
 def build(prefix,roots,end,context,aux):
  flat=[r for rr in roots for r in rr];cls=[i for i,rr in enumerate(roots) for _ in rr];ncl=len(roots);nc=len(context);es=sorted(set(e for rr in end for e in rr));auxs=list(dict.fromkeys(aux))
  return dict(roots=flat,classes=cls,ends=end,contexts=context,aux_labels=auxs,aux_gold=aux,source=bank(prefix+' concept',flat),class_bank=bank(prefix+' class',range(ncl)),context=bank(prefix+' context',context),bind=bank(prefix+' binding',[(c,k) for c in range(ncl) for k in range(nc)]),root=bank(prefix+' motor stem',flat),ending=bank(prefix+' motor ending',es),ending_labels=es,aux=bank(prefix+' motor context',auxs))
 n=build('noun',NROOT,NEND,[(c,num) for num in [1,2] for c in NCASE],PREFIX*2);v=build('verb',VROOT,VEND,['present1sg','present2sg','present3sg','present1pl','present2pl','present3pl','past_m','past_f','past_n','past_pl'],PRON)
 # Second-clause cue produces a physical connector. The phrase transcription
 # uses explicit role ordering; it is not claimed autonomous syntax.
 second=bank('clause presence',[0,1]);connector=bank('connector',['а']);eos=bank('end',['EOS'])
 if a.memory:mem_cue=bank('episodic cue',range(8));mem_hip=bank('hippocampal relay',range(8))
 g=Graph(len(groups),seed=a.seed,threads=a.threads);clink=g.link(second,connector,10);eolink=g.link(second,eos,20)
 for b in [n,v]:
  b['links']={k:g.link(src,dst,d) for k,src,dst,d in [('class',b['source'],b['class_bank'],1),('stem',b['source'],b['root'],3),('binding',b['class_bank']+b['context'],b['bind'],1),('ending',b['bind'],b['ending'],4),('aux',b['context'],b['aux'],1)]}
 out={'scope':__doc__,'seed':a.seed,'cells':g.n,'groups':groups,'training':{'morph_pairs':0,'known_root_events':0,'new_root_events':0},'calibration':[],'test':{},'compound':[]}
 def write():out.update(elapsed_s=time.monotonic()-start,physical=g.b.summary(),contacts=g.lib.f27_contacts());a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 # Teach morphology without any word identities. This is factorized training.
 for b in [n,v]:
  for c,ends in enumerate(b['ends']):
   for k,e in enumerate(ends):
    latent=b['bind'][c*len(b['context'])+k];motor=b['ending'][b['ending_labels'].index(e)];au=b['aux'][b['aux_labels'].index(b['aux_gold'][k])]
    g.teach([b['class_bank'][c],b['context'][k],latent,motor,au],[b['links'][z] for z in ['binding','ending','aux']]);out['training']['morph_pairs']+=1
  # First three roots per class for development only.
  for j,c in enumerate(b['classes']):
   if j%5>=3:continue
   g.teach([b['source'][j],b['class_bank'][c],b['root'][j]],[b['links']['class'],b['links']['stem']]);out['training']['known_root_events']+=1
  for k in ['class','stem','ending','aux']:g.consolidate(b['links'][k],3.,0.,1)
 g.teach([second[0],eos[0]],[clink,eolink]);g.teach([second[1],connector[0],eos[0]],[clink,eolink]);g.consolidate(clink,3.,0.,1);g.consolidate(eolink,3.,0.,1)
 def result(b,r,k,counts):
  c=b['classes'][r];predroot=unique(counts,b['root']);predend=unique(counts,b['ending']);predaux=unique(counts,b['aux']);predclass=unique(counts,b['class_bank']);predbind=unique(counts,b['bind']);root=b['roots'][b['root'].index(predroot)] if predroot>=0 else None;ending=b['ending_labels'][b['ending'].index(predend)] if predend>=0 else None;aux=b['aux_labels'][b['aux'].index(predaux)] if predaux>=0 else None;gold=b['roots'][r]+b['ends'][c][k];form=root+ending if root is not None and ending is not None else None;return {'root':b['roots'][r],'context':b['contexts'][k],'class':c,'target':gold,'prediction':form,'aux_expected':b['aux_gold'][k],'aux_prediction':aux,'class_correct':predclass==b['class_bank'][c],'binding_correct':predbind==b['bind'][c*len(b['context'])+k],'form_correct':form==gold,'strict':form==gold and aux==b['aux_gold'][k] and predbind==b['bind'][c*len(b['context'])+k],'active_bindings':[b['bind'].index(z) for z in b['bind'] if counts[z]>0]}
 # Calibration exclusively on known roots, four/five cases per class.
 for gain in ([a.fixed_gain] if a.fixed_gain is not None else [.45,.6,.75,.9,1.1]):
  for b in [n,v]:g.consolidate(b['links']['binding'],gain,4.,0)
  rr=[]
  for b in [n,v]:
   for c in range(len(b['ends'])):
    for k in [0,len(b['context'])//2,len(b['context'])-1]:
     r=c*5;counts=g.probe([b['source'][r],b['context'][k]],rest=100);rr.append(result(b,r,k,counts))
  row={'gain':gain,'strict':sum(z['strict'] for z in rr),'n':len(rr),'form':sum(z['form_correct'] for z in rr)};out['calibration'].append(row);print('cal',row,flush=True);write()
 best=max(out['calibration'],key=lambda z:(z['strict'],z['form']));out['selected']=best
 for b in [n,v]:g.consolidate(b['links']['binding'],best['gain'],4.,0)
 # New stems: only a one-shot pairing of concept/grammatical class and root.
 # No stem+inflection pairing, no direct context-target combinations.
 for b in [n,v]:
  for j,c in enumerate(b['classes']):
   if j%5<3:continue
   g.teach([b['source'][j],b['class_bank'][c],b['root'][j]],[b['links']['class'],b['links']['stem']]);out['training']['new_root_events']+=1
  for k in ['class','stem']:g.consolidate(b['links'][k],3.,0.,1)
 p,w=g.export();np.savez_compressed(a.save,contacts=p,weights=w,groups=np.array(groups,dtype=str),seed=a.seed,cells=g.n)
 for name,b in [('noun',n),('verb',v)]:
  rr=[]
  for j in range(len(b['roots'])):
   if j%5<3:continue
   for k in range(len(b['context'])):
    if a.short and k not in [0,5,len(b['context'])-1]:continue
    counts=g.probe([b['source'][j],b['context'][k]],rest=100);rr.append(result(b,j,k,counts))
  out['test'][name]={'rows':rr,'n':len(rr),'strict':sum(x['strict'] for x in rr),'form_correct':sum(x['form_correct'] for x in rr),'class_correct':sum(x['class_correct'] for x in rr),'binding_correct':sum(x['binding_correct'] for x in rr)};print('test',name,{k:z for k,z in out['test'][name].items() if k!='rows'},flush=True);write()
 rng=random.Random(270927);cases=[]
 for j in range(24):
  nr=rng.choice([i for i in range(len(n['roots'])) if i%5>=3]);nk=rng.randrange(len(n['context']));vr=rng.choice([i for i in range(len(v['roots'])) if i%5>=3]);vk=rng.randrange(len(v['context']));two=j%4!=0;cases.append((nr,nk,vr,vk,two))
 for cond in ['intact','no_ending','no_class']:
  rr=[]
  for nr,nk,vr,vk,two in cases if cond=='intact' else cases[:8]:
   q=[n['source'][nr],n['context'][nk],second[int(two)]];q+=([v['source'][vr],v['context'][vk]] if two else []);disabled=[] if cond=='intact' else [b['links']['ending' if cond=='no_ending' else 'class'] for b in [n,v]];counts=g.probe(q,rest=100,disabled=disabled);nn=result(n,nr,nk,counts);vv=result(v,vr,vk,counts) if two else None;con=unique(counts,connector)>=0;end=unique(counts,eos)>=0
   gold=nn['aux_expected']+' '+nn['target']+(', а '+vv['aux_expected']+' '+vv['target'] if two else '')+'.';pred=(nn['aux_prediction']+' '+nn['prediction'] if nn['prediction'] is not None and nn['aux_prediction'] is not None else None)
   if two:pred=(pred+', а '+vv['aux_prediction']+' '+vv['prediction'] if pred is not None and con and vv['prediction'] is not None and vv['aux_prediction'] is not None else None)
   elif con:pred=None
   if pred is not None:pred+='.'
   strict=bool(pred==gold and end and nn['strict'] and (not two or vv['strict']));rr.append({'target':gold,'prediction':pred,'two_clauses':two,'strict':strict,'noun':nn,'verb':vv,'connector_active':con,'eos_active':end})
  out['compound'].append({'condition':cond,'strict':sum(x['strict'] for x in rr),'n':len(rr),'rows':rr});print('compound',cond,sum(x['strict'] for x in rr),len(rr),flush=True);write()
 if a.memory:
  # Episodic association is arbitrary; contexts used later were never taught
  # with the episodic cues. The same physical morphology path handles recall.
  rng=random.Random(272722);newn=[i for i in range(len(n['roots'])) if i%5>=3];newv=[i for i in range(len(v['roots'])) if i%5>=3];maps=[(rng.choice(newn),rng.choice(newv)) for _ in mem_cue]
  f=g.link(mem_cue,mem_hip,1);fn=g.link(mem_hip,n['source'],1);fv=g.link(mem_hip,v['source'],1);sn=g.link(mem_cue,n['source'],1);sv=g.link(mem_cue,v['source'],1)
  for i,(nr,vr) in enumerate(maps):g.teach([mem_cue[i],mem_hip[i],n['source'][nr],v['source'][vr]],[f,fn,fv])
  for ll in [f,fn,fv]:g.consolidate(ll,3.,0.,1)
  probes=[(i,rng.randrange(12),rng.randrange(10)) for i in range(8) for _ in range(3)]
  def mem_eval(off):
   rr=[]
   for i,nk,vk in probes:
    nr,vr=maps[i];counts=g.probe([mem_cue[i],n['context'][nk],v['context'][vk],second[1]],rest=150,disabled=off);nn=result(n,nr,nk,counts);vv=result(v,vr,vk,counts);con=unique(counts,connector)>=0;end=unique(counts,eos)>=0;target=nn['aux_expected']+' '+nn['target']+', а '+vv['aux_expected']+' '+vv['target']+'.';pred=None
    if con and end and nn['prediction'] and nn['aux_prediction'] and vv['prediction'] and vv['aux_prediction']:pred=nn['aux_prediction']+' '+nn['prediction']+', а '+vv['aux_prediction']+' '+vv['prediction']+'.'
    rr.append({'episode':i,'target':target,'prediction':pred,'strict':bool(nn['strict'] and vv['strict'] and con and end and pred==target),'noun':nn,'verb':vv})
   return {'n':len(rr),'strict':sum(z['strict'] for z in rr),'rows':rr}
  before=mem_eval([sn,sv]);control=mem_eval([f,fn,fv,sn,sv]);
  # Cortical association learned during physical recall; no correct concept
  # stimulated by host. Slow links are disabled while collecting local spikes.
  for ll in [sn,sv]:g.lib.f27_link_enable(ll,0)
  for i in range(8):
   g.reset();g.lib.f27_enable(1);g.advance([mem_cue[i]],100);assert g.lib.f27_observe(sn)==0 and g.lib.f27_observe(sv)==0
  for ll in [sn,sv]:g.consolidate(ll,3.,0.,1);g.lib.f27_link_enable(ll,1)
  after=mem_eval([f,fn,fv]);out['memory_to_language']={'scope':'Same trained morphology graph, externally supplied episode and grammar contexts. Two fast physical steps activate noun/verb concept cues, then physical class and suffix paths. No intermediate host answer. Slow path learns from physical recall. Fixed transcription order, not autonomous grammar.','mappings':maps,'fast_only':before,'disconnected':control,'consolidated_fast_off':after};print('memory-to-language',before['strict'],control['strict'],after['strict'],len(probes),flush=True);write()
  pp,ww=g.export();np.savez_compressed(a.save,contacts=pp,weights=ww,groups=np.array(groups,dtype=str),seed=a.seed,cells=g.n)
 assert out['physical']['invalid_compartment_steps']==0
if __name__=='__main__':main()
