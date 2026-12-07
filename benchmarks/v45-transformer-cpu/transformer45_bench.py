"""Matched V45 benchmark. No test answer enters training/inference. CPU only.
A conventional decoder-only Transformer replaces physical transition and word
readout; both solvers use the same external V10/V11 hypothesis library.
Two budgets: one exposure per supervised record; equal local training wall time
(repeated presentations allowed). Historical parent pretraining is not matched.
"""
import argparse, copy, itertools, json, math, os, random, resource, statistics, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from transfer45 import N, PATHS, PERMS, apply

VOCAB=['BOS','TRANS','SAY']+[f'W{i}' for i in range(3)]+[f'S{i}' for i in range(6)]+[f'A{i}' for i in range(3)]+[f'C{i}' for i in range(2)]+[f'L{i}' for i in range(8)]
ID={v:i for i,v in enumerate(VOCAB)}; STATES=[ID[f'S{i}'] for i in range(6)]; WORDS=[ID[f'L{i}'] for i in range(8)]
def transition_prompt(w,s,a):return [ID['BOS'],ID['TRANS'],ID[f'W{w}'],STATES[s],ID[f'A{a}']]
def speech_prompt(w,s,c):return [ID['BOS'],ID['SAY'],ID[f'W{w}'],STATES[s],ID[f'C{c}']]
def speech_labels(s,c):return [6,s,7] if c==0 else [s,6,7]

class Transformer(nn.Module):
 def __init__(self):
  super().__init__();d=64;self.token=nn.Embedding(len(VOCAB),d);self.position=nn.Embedding(16,d)
  self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(d_model=d,nhead=4,dim_feedforward=128,dropout=0.,activation='gelu',batch_first=True,norm_first=True) for _ in range(2)])
  self.norm=nn.LayerNorm(d);self.output=nn.Linear(d,len(VOCAB),bias=False)
 def forward(self,x):
  n=x.shape[1];h=self.token(x)+self.position(torch.arange(n,device=x.device));mask=torch.ones(n,n,dtype=torch.bool,device=x.device).triu(1)
  for b in self.blocks:h=b(h,src_mask=mask,is_causal=True)
  return self.output(self.norm(h))

def dataset(data):
 records=[]
 for w in data['worlds']:
  for s,a,d in w['observations']:records.append((transition_prompt(w['id'],s,a),[STATES[d]]))
 for c in range(2):
  for w in data['worlds']:
   for s in range(N):records.append((speech_prompt(w['id'],s,c),[WORDS[j] for j in speech_labels(s,c)]))
 assert len(records)==90
 return records

def tensors(records):
 x=torch.zeros((len(records),7),dtype=torch.long);y=torch.full_like(x,-100)
 for i,(p,t) in enumerate(records):
  seq=p+t;x[i,:len(seq)-1]=torch.tensor(seq[:-1]);y[i,len(p)-1:len(seq)-1]=torch.tensor(t)
 return x,y

def train(data,budget,seed):
 torch.manual_seed(seed);model=Transformer();opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01);x,y=tensors(dataset(data));rng=random.Random(seed+2);idx=list(range(len(x)));rng.shuffle(idx)
 model.train();elapsed=0.;steps=0;seen=0;target_tokens=0;input_positions=0;loss=0.
 def step(ids):
  nonlocal elapsed,steps,seen,target_tokens,input_positions,loss
  t=time.perf_counter();opt.zero_grad(set_to_none=True);pred=model(x[ids]);l=F.cross_entropy(pred.reshape(-1,len(VOCAB)),y[ids].reshape(-1),ignore_index=-100);l.backward();opt.step();loss=float(l.detach());elapsed+=time.perf_counter()-t;steps+=1;seen+=len(ids);target_tokens+=int((y[ids]!=-100).sum());input_positions+=7*len(ids)
 for i in idx:step([i])
 first=(copy.deepcopy(model),dict(train_s=elapsed,updates=steps,examples_seen=seen,target_tokens=target_tokens,padded_input_positions=input_positions,last_loss=loss))
 while elapsed<budget:
  rng.shuffle(idx)
  for j in range(0,len(idx),18):
   if elapsed>=budget:break
   step(idx[j:j+18])
 second=(model,dict(train_s=elapsed,updates=steps,examples_seen=seen,target_tokens=target_tokens,padded_input_positions=input_positions,last_loss=loss))
 return first,second

@torch.inference_mode()
def evaluate(model,data):
 model.eval();calls=0
 def next_id(prompt,allowed):
  nonlocal calls
  calls+=1;logit=model(torch.tensor([prompt],dtype=torch.long))[0,-1,allowed];return allowed[int(logit.argmax())]
 def recall(w,s,a):return STATES.index(next_id(transition_prompt(w,s,a),STATES))
 def say(w,s,c):
  prompt=speech_prompt(w,s,c);out=[]
  for _ in range(8):
   j=next_id(prompt,WORDS);prompt.append(j);out.append(WORDS.index(j))
   if j==WORDS[7]:break
  return out
 # Warm-up excluded from measurements; no learned updates and no labels used.
 for _ in range(10):recall(0,0,0);say(0,0,0)
 calls=0;start=time.perf_counter();maps=[[[recall(w,s,a) for s in range(N)] for a in range(3)] for w in range(3)];map_s=time.perf_counter()-start
 observed=sum(maps[w['id']][a][s]==d for w in data['worlds'] for s,a,d in w['observations']);source=[maps[0][j] for j in data['worlds'][0]['perm']];rows=[];host_s=0.;cache={}
 for z in data['transfer']:
  w=z['world'];x=z['x'];c=z['context'];task=(w,z['task']);t=time.perf_counter()
  if task not in cache:
   demo=z['source_demo'];paths=[p for p in PATHS if all(apply(source,p,s)==d for s,d in demo)];hyp=[(p,m) for p in paths for m in PERMS]
   # Fixed original support labels: identical information for both solvers.
   for s,d in z['calibration']:hyp=[(p,m) for p,m in hyp if apply(maps[w],p,s,m)==d]
   cache[task]=hyp
  hyp=cache[task];preds={apply(maps[w],p,x,m) for p,m in hyp};host_s+=time.perf_counter()-t
  row=dict(world=w,task=z['task'],x=x,context=c,expected=z['expected'],consensus=sorted(preds),physical=None,tokens=[],exact=False,execution_s=0.)
  if len(preds)==1:
   p,m=hyp[0];program=[m[k] for k in p];s=x;t=time.perf_counter()
   for a in program:s=recall(w,s,a)
   words=say(w,s,c);wall=time.perf_counter()-t;row.update(program=program,physical=s,tokens=words,execution_s=wall,exact=s==z['expected'] and words==speech_labels(z['expected'],c))
  rows.append(row)
 # Separate decoding-only pilot on the 36 lexical teaching cues, not held-out language.
 t=time.perf_counter();lex=[say(w,s,c) for c in range(2) for w in range(3) for s in range(6)];lex_s=time.perf_counter()-t
 return dict(observed_correct=observed,observed_total=54,map_recall_s=map_s,host_s=host_s,rows=rows,exact=sum(z['exact'] for z in rows),abstained=sum(z['physical'] is None for z in rows),wrong=sum(z['physical'] is not None and not z['exact'] for z in rows),emitted_tokens=sum(len(z['tokens']) for z in rows),execution_s=sum(z['execution_s'] for z in rows),decode_only_s=lex_s,decode_only_tokens=sum(map(len,lex)),decode_only_exact=sum(y==speech_labels(s,c) for y,(c,w,s) in zip(lex,itertools.product(range(2),range(3),range(6)))),forward_calls=calls)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--native',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1);data=json.loads(a.native.read_text());seed=data['seed'];b=data['timing'];budget=sum(b['relation_training_s'])+sum(b['speech_training_s']);records=dataset(data)
 first,second=train(data,budget,seed);result=dict(seed=seed,torch=torch.__version__,threads=torch.get_num_threads(),device='CPU',dtype='float32',architecture=dict(layers=2,hidden=64,heads=4,ffn=128,vocab=len(VOCAB),position_capacity=16,parameters=sum(p.numel() for p in second[0].parameters()),optimizer='AdamW lr=.003 wd=.01',causal_attention=True,kv_cache=False),unique_examples=len(records),unique_transition_examples=54,unique_speech_examples=36,unique_target_tokens=sum(len(t) for _,t in records),native_local_train_s=budget,modes={})
 for name,(m,training) in [('equal_examples',first),('equal_wall',second)]:
  result['modes'][name]=dict(training=training,evaluation=evaluate(m,data));z=result['modes'][name];print(seed,name,z['training'],{k:z['evaluation'][k] for k in ['observed_correct','exact','abstained','wrong','emitted_tokens','execution_s','map_recall_s','host_s']},flush=True)
 result['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;a.output.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
