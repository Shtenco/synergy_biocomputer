"""V51 long Russian text pilot. Same 50 ordered documents, fresh task weights.
Physical paragraph memory (host codebook/readout), matched paragraph Transformer,
word Transformer, and empirical lookup. No claim of novel prose within paragraphs.
All paragraph roles/order labels are evaluation-only. No minimum length forcing.
"""
import argparse,collections,ctypes as ct,hashlib,itertools,json,os,random,re,resource,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'engine'))
EOS='<EOS>'; UNK='<UNK>'; SEP='<P>'
DEV=51101; TEST=[51111,51121,51131]
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def corpus(seed):
 r=random.Random(seed);tracks={};bank={};metadata={}
 for x in re.split(r'^# ',(ROOT/'corpus51.txt').read_text(),flags=re.M)[1:]:
  name,body=x.split('\n',1);sections=[g.split('\n|\n') for g in body.strip().split('\n==\n')];ids=[]
  for i,g in enumerate(sections):
   row=[]
   for j,p in enumerate(g):
    token='P'+hashlib.sha256(p.encode()).hexdigest()[:12];assert token not in bank;bank[token]=p.strip();metadata[token]=(name,i);row.append(token)
   ids.append(row)
  tracks[name]=ids
 records=[]
 for k,(prompt,groups) in enumerate(tracks.items()):
  comb=list(itertools.product(*groups));r.shuffle(comb)
  for q in comb[:13 if k<2 else 12]:records.append(dict(prompt=prompt,paragraphs=list(q),text='\n\n'.join(bank[t] for t in q)))
 r.shuffle(records);assert len(records)==50 and len({x['text'] for x in records})==50 and min(len(x['text']) for x in records)>=2000
 # Codebook is derived only from observed paragraphs, not unseen evaluation items.
 observed={p for z in records for p in z['paragraphs']};bank={p:bank[p] for p in sorted(observed)};metadata={p:metadata[p] for p in bank}
 prompts=[p for p in tracks for _ in range(2)];r.shuffle(prompts);prompts+=['post|город','story|город'];queries=[dict(prompt=p,sample=i,known=p in tracks) for i,p in enumerate(prompts)]
 return records,bank,metadata,queries

def sample(probs,rng,temp=1.,top=0):
 p=np.asarray(probs,dtype=np.float64).copy();p[~np.isfinite(p)]=0;p=np.maximum(p,0)
 if top and len(p)>top:p[np.argsort(p)[:-top]]=0
 if p.sum()==0:return None
 p=p**(1/temp);p/=p.sum();return int(rng.choice(len(p),p=p))

def lex(text):return re.findall(r'\w+|[^\w\s]',text,flags=re.UNICODE)
def words(text):return re.findall(r'\w+|[^\w\s]',text.lower(),flags=re.UNICODE)
def detok(toks):
 s=' '.join(toks).replace(' '+SEP+' ','\n\n').replace(SEP,'\n\n');s=re.sub(r' +([.,!?;:])',r'\1',s);return s.strip()
def score(q,text,ended,blocks,records,bank,meta,seconds,units,**extra):
 # Format/novelty diagnostics only. No independent quality judgment implied.
 w=words(text);grams=[tuple(w[i:i+4]) for i in range(max(0,len(w)-3))];train4={tuple(z[i:i+4]) for x in records for z in [words(x['text'])] for i in range(max(0,len(z)-3))}
 para=text.split('\n\n') if text else [];matches={p:k for k,p in bank.items()};exact_blocks=[matches.get(p) for p in para];known=q['known'];m=[meta.get(x) for x in exact_blocks]
 structured=bool(known and len(m)==6 and all(z is not None and z[0]==q['prompt'] and z[1]==i for i,z in enumerate(m)))
 anchors={'сад':['сад','сада','саду','садом'],'маяк':['маяк','маяка','маяку','маяком','маяке'],'город':['город','города','городе','городу']};topic=q['prompt'].split('|')[1];hit=any(x in w for x in anchors[topic])
 novel=text not in {x['text'] for x in records};long=len(text)>=2000;distinct=len(set(grams))/len(grams) if grams else 0.;copied=sum(g in train4 for g in grams)/len(grams) if grams else 0.
 return dict(q=q,text=text,chars=len(text),surface_units=len(lex(text)),model_units=units,eos=ended,paragraphs=len(para),exact_paragraphs=sum(z is not None for z in exact_blocks),distinct_paragraphs=len(set(para)),novel_full_document=novel,long=long,topic_anchor=hit,distinct_4gram=distinct,train_4gram_fraction=copied,structured_order=structured,long_novel_ordered=bool(long and novel and structured and ended),long_terminated=bool(long and ended),seconds=seconds,blocks=blocks,**extra)

def native(seed,out,gain=12.):
 from graph27 import Graph
 rec,bank,meta,qs=corpus(seed);prompts=sorted({x['prompt'] for x in rec});vocab=list(bank)+[EOS];keys=prompts+list(bank);cells=max(1000,((20*(len(vocab)+len(keys))+199)//200)*200);start=time.perf_counter();os.environ['BIO_ENGINE']=str(ROOT/'engine/deep_v50_text.so');g=Graph(cells//20,cells,seed,2);l=g.lib
 for name,args,ret in [('configure36',[ct.c_int,ct.c_float],None),('configure_chem37',[ct.c_int],ct.c_int),('f30_capture_pre',[ct.c_int],ct.c_int),('f30_observe_post',[ct.c_int,ct.c_float],ct.c_int)]:
  f=getattr(l,name);f.argtypes=args;f.restype=ret
 l.configure36(2,0);assert l.configure_chem37(1)==0;ids=iter(random.Random(seed+5110).sample(range(g.groups),len(vocab)+len(keys)));src={w:next(ids) for w in keys};dst=[next(ids) for w in vocab];link=g.link(list(src.values()),dst,3);assert len(g.export()[1])==0;setup=time.perf_counter()-start
 seen=[];t=time.perf_counter()
 for z in rec:
  seq=[z['prompt']]+z['paragraphs']+[EOS]
  for a,b in zip(seq,seq[1:]):
   g.reset();l.f27_enable(0);g.advance([src[a]],30);assert l.f30_capture_pre(link)==0;g.reset();g.advance([dst[vocab.index(b)]],30);assert l.f30_observe_post(link,1.)==0
  g.consolidate(link,gain,0.,2);seen.append(z)
 train=time.perf_counter()-t
 def probe(q,cut=False):
  rng=np.random.default_rng(seed*100+q['sample']);a=q['prompt'];output=[];trace=[];ended=False;t=time.perf_counter()
  for _ in range(12):
   if a not in src:break
   c=g.probe([src[a]],rest=50,disabled=[link] if cut else []);counts=c[dst].astype(int);w=np.where(counts>=4,counts,0);j=sample(w,rng)
   trace.append(dict(cue=a,spikes=counts.tolist(),chosen=None if j is None else vocab[j]))
   if j is None:break
   a=vocab[j]
   if a==EOS:ended=True;break
   output.append(a)
  return score(q,'\n\n'.join(bank[p] for p in output),ended,output,rec,bank,meta,time.perf_counter()-t,len(output)+int(ended),trace=trace)
 rows=[probe(q) for q in qs];cut=probe(qs[0],True);restored=probe(qs[0]);assert cut['chars']==0 and restored['text']==rows[0]['text']
 report=dict(model='native_paragraph',seed=seed,train=seen,stream_sha256=digest(seen),train_s=train,setup_s=setup,presentations=len(seen),association_pairs=7*len(seen),cells=cells,contacts=len(g.export()[1]),vocab=vocab,physical=g.b.summary(),rows=rows,cut=cut,restored=restored,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);dump(out,report);print('native',seed,train,[(r['chars'],r['long_novel_ordered']) for r in rows],flush=True)

def transformer(seed,mode,out,lr=.003,width=128):
 import torch
 from torch import nn
 from torch.nn import functional as F
 torch.manual_seed(seed);rec,bank,meta,qs=corpus(seed);prompts=sorted({x['prompt'] for x in rec});tokens=sorted(set(t for z in rec for t in lex(z['text']))) if mode=='word' else list(bank)
 vocab=[UNK]+prompts+[EOS]+([SEP] if mode=='word' else [])+tokens;assert len(vocab)==len(set(vocab));ids={t:i for i,t in enumerate(vocab)};nctx=640 if mode=='word' else 16
 class Block(nn.Module):
  def __init__(self):
   super().__init__();self.n1=nn.LayerNorm(width);self.n2=nn.LayerNorm(width);self.qkv=nn.Linear(width,3*width);self.proj=nn.Linear(width,width);self.ff=nn.Sequential(nn.Linear(width,width*2),nn.GELU(),nn.Linear(width*2,width))
  def forward(self,x,cache=None):
   b,n,d=x.shape;q,k,v=self.qkv(self.n1(x)).reshape(b,n,3,4,d//4).permute(2,0,3,1,4).unbind(0)
   if cache is not None:k=torch.cat([cache[0],k],dim=2);v=torch.cat([cache[1],v],dim=2)
   a=F.scaled_dot_product_attention(q,k,v,is_causal=cache is None);x=x+self.proj(a.transpose(1,2).reshape(b,n,d));return x+self.ff(self.n2(x)),(k,v)
 class M(nn.Module):
  def __init__(self):
   super().__init__();self.emb=nn.Embedding(len(vocab),width);self.pos=nn.Embedding(nctx,width);self.layers=nn.ModuleList([Block(),Block()]);self.norm=nn.LayerNorm(width);self.head=nn.Linear(width,len(vocab),bias=False)
  def forward(self,x,cache=None):
   past=0 if cache is None else cache[0][0].shape[2];h=self.emb(x)+self.pos(torch.arange(past,past+x.shape[1]));nc=[]
   for i,b in enumerate(self.layers):h,c=b(h,None if cache is None else cache[i]);nc.append(c)
   return self.head(self.norm(h)),nc
 start=time.perf_counter();m=M();opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01);setup=time.perf_counter()-start;train=0.;seen=[];losses=[];train_positions=0
 for z in rec:
  if mode=='word':seq=[z['prompt']]+list(itertools.chain.from_iterable((lex(bank[p])+([SEP] if i+1<len(z['paragraphs']) else [])) for i,p in enumerate(z['paragraphs'])))+[EOS]
  else:seq=[z['prompt']]+z['paragraphs']+[EOS]
  assert len(seq)<=nctx;seq=[ids[t] for t in seq];x=torch.tensor([seq[:-1]]);y=torch.tensor(seq[1:]);t=time.perf_counter();opt.zero_grad(set_to_none=True);logits,_=m(x);loss=F.cross_entropy(logits[0],y);loss.backward();opt.step();train+=time.perf_counter()-t;losses.append(float(loss.detach()));seen.append(z);train_positions+=len(seq)-1
 allowed=[ids[t] for t in ([EOS,SEP]+tokens if mode=='word' else [EOS]+tokens)]
 @torch.inference_mode()
 def probe(q):
  rng=np.random.default_rng(seed*100+q['sample']);current=ids.get(q['prompt'],ids[UNK]);cache=None;output=[];ended=False;t=time.perf_counter()
  # No artificial length minimum, no forced paragraphs, no grammar filters.
  # Unknown prompt is abstained consistently with the native/lookup codebook.
  for _ in range((480 if mode=='word' else 12) if q['known'] else 0):
   logits,cache=m(torch.tensor([[current]]),cache);p=torch.softmax(logits[0,-1,allowed],dim=0).numpy();j=sample(p,rng,temp=.8,top=12 if mode=='word' else 0);a=vocab[allowed[j]]
   if a==EOS:ended=True;break
   output.append(a);current=ids[a]
  text=detok(output) if mode=='word' else '\n\n'.join(bank[p] for p in output)
  return score(q,text,ended,output if mode=='paragraph' else [],rec,bank,meta,time.perf_counter()-t,len(output)+int(ended),output_tokens=output)
 m.eval();probe(qs[0]);rows=[probe(q) for q in qs];report=dict(model='transformer_'+mode,seed=seed,train=seen,stream_sha256=digest(seen),train_s=train,setup_s=setup,presentations=len(seen),updates=50,target_positions=train_positions,losses=losses,parameters=sum(p.numel() for p in m.parameters()),vocab_size=len(vocab),width=width,lr=lr,rows=rows,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);dump(out,report);print(mode,seed,train,[(r['chars'],r['long_novel_ordered']) for r in rows],flush=True);return report

def lookup(seed,out):
 rec,bank,meta,qs=corpus(seed);counts=collections.defaultdict(collections.Counter)
 for z in rec:
  seq=[z['prompt']]+z['paragraphs']+[EOS]
  for a,b in zip(seq,seq[1:]):counts[a][b]+=1
 rows=[]
 for q in qs:
  rng=np.random.default_rng(seed*100+q['sample']);a=q['prompt'];output=[];ended=False;t=time.perf_counter()
  for _ in range(12):
   if a not in counts:break
   keys=sorted(counts[a]);j=sample([counts[a][k] for k in keys],rng);a=keys[j]
   if a==EOS:ended=True;break
   output.append(a)
  rows.append(score(q,'\n\n'.join(bank[p] for p in output),ended,output,rec,bank,meta,time.perf_counter()-t,len(output)+int(ended)))
 dump(out,dict(model='lookup_paragraph',seed=seed,stream_sha256=digest(rec),presentations=len(rec),rows=rows));print('lookup',seed,[(r['chars'],r['long_novel_ordered']) for r in rows],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['native','paragraph','word','lookup']);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--lr',type=float,default=.003);p.add_argument('--width',type=int,default=128);p.add_argument('--gain',type=float,default=12.);a=p.parse_args()
 if a.mode=='native':native(a.seed,a.out,a.gain)
 elif a.mode=='lookup':lookup(a.seed,a.out)
 else:
  import torch;torch.set_num_threads(2);torch.set_num_interop_threads(1);transformer(a.seed,a.mode,a.out,a.lr,a.width)
