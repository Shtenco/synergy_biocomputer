"""Extend the immutable V20 100k corpus to 200k, with 2 new shapes and no split overlap.
Old rows remain byte-identical after decompression. New combination groups contain
at least one new shape; stratified by second shape, all splits cover all 12 shapes.
Teacher text and answers are environment metadata, never a hidden input to the physical solver.
"""
import argparse, collections, gzip, hashlib, itertools, json, random, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'apex_bio_v27'))
from dataset20 import SHAPES as OLD_SHAPES,COLORS,DIR,NAMES,result
SHAPES=OLD_SHAPES+['трапеция','шестиугольник']

def render(row,step=0,n=32):
 pal=np.array([[1,.1,.1],[.1,1,.1],[.1,.1,1],[1,1,.1],[1,1,1],[.7,.2,1]],np.float32);canvas=np.zeros((n,n,3),np.float32);y,x=np.mgrid[-1:1:complex(n),-1:1:complex(n)]
 for j in range(2):
  pos=row['first_xy'] if j==0 else row[['object_xy','next_xy','next2_xy'][step]];u=(x-pos[0])/row['size'][j];v=(y-pos[1])/row['size'][j];r=np.hypot(u,v);a=np.abs(u);b=np.abs(v);k=row['shapes'][j]
  q=[1-r,1-np.maximum(a,b),np.minimum(1-r,r-.55),np.maximum(np.minimum(.3-a,1-b),np.minimum(1-a,.3-b)),.77+.23*np.cos(5*np.arctan2(v,u))-r,np.minimum(v+1,np.minimum(1-v,(1-v)*.58-a)),1-np.hypot(u*.7,v*1.2),1-a-b,1-np.maximum(a*.7,b*1.25),np.minimum(1-r,np.hypot(u-.45,v)-.85),np.minimum(1-b,.7+.25*v-a),1-np.maximum(a,.5*a+.8660254*b)][k]
  mask=np.clip(q*n*.25+.5,0,1)[...,None];canvas=canvas*(1-mask)+mask*pal[row['colors'][j]]
 return canvas

def new_row(split,i,group,r):
 s,a,o=group;kind=i%4;cs,co=r.sample(range(6),2);sx,sy=[round(r.uniform(-.55,.55),5) for _ in range(2)];xy=[round(r.uniform(-.55,.55),5) for _ in range(2)];d=round(r.uniform(.08,.38),5);rule=1 if kind!=3 or r.random()<.5 else -1;end=result(xy,a,d,rule);actual=NAMES[a if rule==1 else a^1];a2=r.randrange(4);d2=round(r.uniform(.08,.38),5);end2=result(end,a2,d2,rule);actual2=NAMES[a2 if rule==1 else a2^1];size=[round(r.uniform(.13,.30),5) for _ in range(2)];prefix=f'На экране два предмета: {SHAPES[s]} {COLORS[cs]} цвета и {SHAPES[o]} {COLORS[co]} цвета.'
 if kind==0:teacher=prefix;question='Как называется второй предмет?';answer=SHAPES[o]
 elif kind==1:teacher=f'{prefix} Второй предмет движется {actual}.';question='Куда движется второй предмет?';answer=actual
 elif kind==2:teacher=f'{prefix} Сначала второй предмет движется {actual}, затем {actual2}.';question='Куда он движется после первого перемещения?';answer=actual2
 else:teacher=f'{prefix} Команда: {NAMES[a]}. Второй предмет движется {actual}.';question='Совпало ли движение с командой?';answer='да' if rule==1 else 'нет'
 return {'id':f'v31-{split}-{i:06d}','seed':r.getrandbits(63),'task':kind,'shapes':[s,o],'colors':[cs,co],'size':size,'first_xy':[sx,sy],'object_xy':xy,'action':a,'distance':d,'rule':rule,'next_xy':end,'action2':a2,'distance2':d2,'next2_xy':end2,'teacher':teacher,'question':question,'answer':answer}

def generate(parent,dest):
 dest.mkdir(parents=True,exist_ok=True);rng=random.Random(3102026);groups={s:[] for s in ('train','dev','test')}
 for o in range(12):
  q=[(s,a,o) for s,a in itertools.product(range(12),range(4)) if s>=10 or o>=10];rng.shuffle(q);k=max(1,len(q)//10);groups['dev']+=q[:k];groups['test']+=q[k:2*k];groups['train']+=q[2*k:]
 ids=set();seeds=set();manifest={};combs={};
 for split,n in [('train',80000),('dev',10000),('test',10000)]:
  r=random.Random(3103100+len(split));q=groups[split];rng.shuffle(q);h=hashlib.sha256();oldh=hashlib.sha256();c=collections.Counter();task=collections.Counter();combo=set();count=0
  def check(row):
   nonlocal count
   assert row['id'] not in ids and row['seed'] not in seeds;ids.add(row['id']);seeds.add(row['seed']);combo.add((row['shapes'][0],row['action'],row['shapes'][1]));c[row['shapes'][1]]+=1;task[row['task']]+=1;count+=1
   assert row['next_xy']==result(row['object_xy'],row['action'],row['distance'],row['rule']);assert row['next2_xy']==result(row['next_xy'],row['action2'],row['distance2'],row['rule'])
   if count%1000==1:
    for step in range(3):assert render(row,step).shape==(32,32,3) and np.isfinite(render(row,step)).all()
  with gzip.GzipFile(filename=str(dest/f'world31_{split}.jsonl.gz'),mode='wb',mtime=0) as out:
   with gzip.open(parent/f'world20_{split}.jsonl.gz','rb') as f:
    for line in f:check(json.loads(line));oldh.update(line);h.update(line);out.write(line)
   assert count==n
   for i in range(n):
    row=new_row(split,i,q[i%len(q)],r);check(row);line=(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode();h.update(line);out.write(line)
  assert count==2*n and len(c)==12;combs[split]=combo
  manifest[split]=dict(n=count,old=n,new=n,old_uncompressed_sha256=oldh.hexdigest(),uncompressed_sha256=h.hexdigest(),shape_counts={SHAPES[k]:c[k] for k in range(12)},task_counts=task,combinations=len(combo),group_list=sorted(combo))
 for a,b in itertools.combinations(combs,2):assert not combs[a]&combs[b],(a,b)
 assert len(ids)==len(seeds)==200000
 manifest['audit']={'unique_ids':len(ids),'unique_seeds':len(seeds),'split_combinations_disjoint':True,'old_records_preserved':True,'all_12_shapes_in_each_split':True,'training_completed':False}
 (dest/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');print({s:manifest[s]['n'] for s in combs})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--dest',type=Path,default=ROOT/'dataset');a=p.parse_args();generate(a.parent,a.dest)
