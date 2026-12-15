"""One physical network: paired visual and spoken-word cues -> learned motor ensembles.
Fixed output lexicon and three role banks; no host-generated content at recall.
Physical onset used for order diagnostic, not predeclared textual order in strict score."""
import argparse,ctypes as ct,json,time,hashlib,itertools
from pathlib import Path
import numpy as np
from bench import Brain,F
from dataset26 import *
I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');U8=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
class Lex:
 def __init__(self,n=4000,seed=42,threads=1,existing=None,width=12):
  self.b=existing or Brain(n,seed,threads);self.lib=self.b.lib;self.n=n;self.h=n//2;self.g=len(WORDS);self.w=width;self.i=4
  for name,args,ret in [('lex_init',[ct.c_int]*5+[I],ct.c_int),('lex_indices',[I]*6,None),('lex_enable',[ct.c_int]*3,None),('lex_reset',[],None),('lex_observe',[ct.c_int],None),('lex_observe_order',[ct.c_int],None),('lex_consolidate',[ct.c_float]*5+[ct.c_int],ct.c_int),('lex_first',[I],None),('lex_size',[],ct.c_int),('lex_weights',[F,ct.c_int],None),('lex_delays',[U8,ct.c_int],None),('reset_probe',[],None)]:
   f=getattr(self.lib,name);f.argtypes=args;f.restype=ret
  assert self.lib.lex_init(DV,DA,self.g,width,self.i,np.array(ROLES,np.int32))==0
  self.ve,self.vi,self.ae,self.ai,self.e,self.inh=[np.empty(d,np.int32) for d in [DV,DV,DA,DA,self.g*width,self.g*self.i]];self.lib.lex_indices(self.ve,self.vi,self.ae,self.ai,self.e,self.inh);self.e=self.e.reshape(self.g,width);self.inh=self.inh.reshape(self.g,self.i);self.lib.configure(0,1);self.lib.lex_enable(0,0,0)
 def reset(self):self.lib.reset_probe();self.lib.lex_reset()
 def currents(self,v=None,a=None,teach=(),amp=30):
  x=np.zeros(self.n,np.float32)
  if v is not None:x[self.ve]=amp*v;x[self.vi]=amp*v
  if a is not None:x[self.ae]=amp*a;x[self.ai]=amp*a
  for w in teach:x[self.e[w]]=amp
  return x
 def advance(self,x=None,steps=30):
  x=np.zeros(self.n,np.float32) if x is None else x;return self.b.advance(x[:self.h],x[self.h:],steps=steps)
 def state(self):
  n=self.lib.lex_size();w=np.empty(n,np.float32);d=np.empty(n,np.uint8);self.lib.lex_weights(w,0);self.lib.lex_delays(d,0);return w,d
 def load(self,w,d):self.lib.lex_weights(w,1);self.lib.lex_delays(d,1)
 def teach(self,rows,audio_per=4):
  self.lib.lex_enable(0,0,0);stats={'visual':[],'audio':[],'order':[]}
  for row in rows:
   ids=[WORDS.index(w) for w in row['teacher']];self.reset();r=self.advance(self.currents(v=visual(row),teach=ids),30);self.lib.lex_observe(0);stats['visual'].append([int((r[self.ve]>0).sum()),int((r[self.vi]>0).sum()),[int(r[self.e[k]].sum()) for k in ids]])
  for j,w in enumerate(WORDS):
   for k in range(audio_per):
    a=acoustic(w,125+12*k,42+4*k);self.reset();r=self.advance(self.currents(a=a,teach=[j]),30);self.lib.lex_observe(1);stats['audio'].append([j,int((r[self.ae]>0).sum()),int(r[self.e[j]].sum())])
   self.reset();r=self.advance(self.currents(teach=[j]),30);self.lib.lex_observe_order(ROLES[j]);stats['order'].append([j,int(r[self.e[j]].sum())])
  return stats
 def probe(self,v=None,a=None,enabled=True,inh=True,memory=False,stim=30,rest=70):
  self.reset();self.lib.lex_enable(enabled,inh,memory);r=self.advance(self.currents(v=v,a=a),stim);r+=self.advance(steps=rest);s=r[self.e].sum(1).astype(int);first=np.empty(self.g,np.int32);self.lib.lex_first(first);return s,first,r[self.inh].sum(1).astype(int)

def decode(s,first):
 pred=[];unique=[]
 for j in range(3):
  ix=np.flatnonzero(np.asarray(ROLES)==j);z=s[ix];pred.append(int(ix[np.argmax(z)]) if z.max()>0 and (z==z.max()).sum()==1 else -1);unique.append(int((z>0).sum())==1)
 ordered=all(k>=0 for k in pred) and all(first[pred[j]]<first[pred[j+1]] for j in range(2));return pred,unique,ordered

def evaluate(l,rows,**kwargs):
 out=[]
 for row in rows:
  s,f,i=l.probe(v=visual(row),**kwargs);p,u,o=decode(s,f);gold=[WORDS.index(w) for w in row['teacher']];pred=[WORDS[j] if j>=0 else '<?>' for j in p];out.append({'id':row['id'],'target':row['teacher'],'prediction':pred,'word_correct':sum(x==y for x,y in zip(p,gold)),'exact':p==gold,'unique':u,'ordered':bool(o),'strict':bool(p==gold and all(u) and o),'spikes':s.tolist(),'first':f.tolist(),'inhib_spikes':i.tolist()})
 return {'n':len(out),'words':sum(x['word_correct'] for x in out),'exact':sum(x['exact'] for x in out),'unique_all':sum(all(x['unique']) for x in out),'ordered':sum(x['ordered'] for x in out),'strict':sum(x['strict'] for x in out),'rows':out}

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('world26.json'));p.add_argument('--output',type=Path,required=True);p.add_argument('--save',type=Path);p.add_argument('--seed',type=int,default=42);p.add_argument('--cells',type=int,default=4000);p.add_argument('--threads',type=int,default=1);p.add_argument('--train-limit',type=int);p.add_argument('--dev-limit',type=int);p.add_argument('--test-limit',type=int);p.add_argument('--pilot',action='store_true');p.add_argument('--gain',type=float,default=8);p.add_argument('--neg',type=float,default=.5);p.add_argument('--inh',type=float,default=.8);a=p.parse_args();start=time.monotonic();data=json.loads(a.data.read_text());l=Lex(a.cells,a.seed,a.threads);out={'scope':'Paired spike statistics, fixed lexical teacher and role banks. Actual physical E/I competition and onset, no text generator or inference teacher. External diagnostic maps word assemblies to words and scores.', 'config':vars(a)|{'data':str(a.data),'output':str(a.output),'save':str(a.save)},'vocab':WORDS,'data_sha256':hashlib.sha256(a.data.read_bytes()).hexdigest(),'calibration':[],'conditions':{}}
 def write():out.update(elapsed_s=time.monotonic()-start,physical=l.b.summary());a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 train=data['train'][:a.train_limit];dev=data['dev'][:a.dev_limit];test=data['test'][:a.test_limit];out['training']=l.teach(train,3 if a.pilot else 5);print('training',len(train),'visual',out['training']['visual'][:2],flush=True);write()
 if a.pilot:
  for gain,neg,inh in itertools.product([3,6,9,12],[.15,.35,.6],[0,.8]):
   assert l.lib.lex_consolidate(gain,8,neg,inh,0,1)==0;res=evaluate(l,dev,inh=inh>0);row={'gain':gain,'neg':neg,'inh':inh,**{k:v for k,v in res.items() if k!='rows'}};out['calibration'].append(row);print(row,flush=True);write()
  best=max(out['calibration'],key=lambda r:(r['exact'],r['words'],r['strict'],r['unique_all']));a.gain=best['gain'];a.neg=best['neg'];a.inh=best['inh'];out['selected']=best
 assert l.lib.lex_consolidate(a.gain,8,a.neg,a.inh,0,1)==0;w,d=l.state();out['contacts']=len(w);out['learned_nonzero']=int((w>0).sum());out['selected_parameters']=[a.gain,a.neg,a.inh]
 if a.save:np.savez_compressed(a.save,w=w,d=d,cells=a.cells,seed=a.seed,vocab=WORDS)
 for name,kw in [('learned',{'inh':True}),('no_lateral',{'inh':False}),('disabled',{'enabled':False})]:
  res=evaluate(l,test,**kw);out['conditions'][name]=res;print(name,{k:v for k,v in res.items() if k!='rows'},flush=True);write()
 audio=[]
 for j,word in enumerate(WORDS):
  for sp,pi in [(181,66),(108,33)]:
   s,f,i=l.probe(a=acoustic(word,sp,pi));p=int(np.argmax(s)) if max(s)>0 and (s==max(s)).sum()==1 else -1;audio.append({'word':word,'prediction':WORDS[p] if p>=0 else None,'correct':p==j,'spikes':s.tolist()})
 out['audio']={'correct':sum(x['correct'] for x in audio),'n':len(audio),'rows':audio};print('audio',out['audio']['correct'],out['audio']['n'],flush=True);write();assert out['physical']['invalid_compartment_steps']==0
if __name__=='__main__':main()
