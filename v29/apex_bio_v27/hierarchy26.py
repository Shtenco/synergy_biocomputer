"""V26 hierarchy: vision -> noun concepts -> morphology and lexical output.
Internal latent allocation is supervised by word teacher; all recall propagation physical."""
from language26 import *
class Hier(Lex):
 def __init__(self,n=4000,seed=42,threads=1,existing=None,width=12):
  super().__init__(n,seed,threads,existing,width);self.g=24;self.roles=ROLES+[3]*6;self.lib.lex_hier_consolidate.argtypes=[ct.c_float]*7+[ct.c_int];self.lib.lex_hier_consolidate.restype=ct.c_int
  assert self.lib.lex_init(DV,DA,self.g,width,self.i,np.array(self.roles,np.int32))==0
  self.ve,self.vi,self.ae,self.ai,self.e,self.inh=[np.empty(d,np.int32) for d in [DV,DV,DA,DA,self.g*width,self.g*self.i]];self.lib.lex_indices(self.ve,self.vi,self.ae,self.ai,self.e,self.inh);self.e=self.e.reshape(self.g,width);self.inh=self.inh.reshape(self.g,self.i);self.lib.configure(0,1);self.lib.lex_enable(0,0,0)
 def teach(self,rows,audio_per=3):
  self.lib.lex_enable(0,0,0);stats={'visual':[],'audio':[],'order':[]}
  for row in rows:
   ids=[WORDS.index(w) for w in row['teacher']]+[18+row['noun']];self.reset();r=self.advance(self.currents(v=visual(row),teach=ids),30);self.lib.lex_observe(0);stats['visual'].append([int((r[self.ve]>0).sum()),int((r[self.vi]>0).sum()),[int(r[self.e[k]].sum()) for k in ids]])
  for j,w in enumerate(WORDS):
   ids=[j]+([18+j-6] if 6<=j<12 else [])
   for k in range(audio_per):
    a=acoustic(w,125+12*k,42+4*k);self.reset();r=self.advance(self.currents(a=a,teach=ids),30);self.lib.lex_observe(1);stats['audio'].append([j,int((r[self.ae]>0).sum()),int(r[self.e[j]].sum())])
   self.reset();r=self.advance(self.currents(teach=[j]),30);self.lib.lex_observe_order(ROLES[j]);stats['order'].append([j,int(r[self.e[j]].sum())])
  return stats
 def consolidate(self,params):assert self.lib.lex_hier_consolidate(*params)==0

def predict(s,f):
 p=[];u=[]
 for j in range(4):
  a=f[j*6:j*6+6];q=np.where(a<0,100000,a);m=q.min();p.append(j*6+int(q.argmin()) if m<100000 and (q==m).sum()==1 else -1);u.append(int((s[j*6:j*6+6]>0).sum())==1)
 return p,u

def assess(l,rows,**kw):
 out=[]
 for row in rows:
  s,f,i=l.probe(v=visual(row),**kw);p,u=predict(s,f);gold=[WORDS.index(w) for w in row['teacher']]+[18+row['noun']];cp,cu,co=decode(s[:18],f[:18]);o=all(k>=0 for k in p[:3]) and all(f[p[j]]<f[p[j+1]] for j in range(2));out.append({'id':row['id'],'target':row['teacher'],'prediction':[WORDS[k] if 0<=k<18 else '<?>' for k in p[:3]],'latent_prediction':NOUNS[p[3]-18] if p[3]>=18 else None,'word_correct':[int(p[j]==gold[j]) for j in range(4)],'count_correct':[int(cp[j]==gold[j]) for j in range(3)],'exact':p[:3]==gold[:3],'count_exact':cp==gold[:3],'unique':u,'ordered':bool(o),'strict':bool(p[:3]==gold[:3] and all(u[:3]) and o),'spikes':s.tolist(),'first':f.tolist(),'inhib_spikes':i.tolist()})
 return {'n':len(out),'words':np.sum([r['word_correct'] for r in out],axis=0).tolist(),'count_words':np.sum([r['count_correct'] for r in out],axis=0).tolist(),'exact':sum(r['exact'] for r in out),'count_exact':sum(r['count_exact'] for r in out),'unique_all':sum(all(r['unique'][:3]) for r in out),'ordered':sum(r['ordered'] for r in out),'strict':sum(r['strict'] for r in out),'rows':out}
