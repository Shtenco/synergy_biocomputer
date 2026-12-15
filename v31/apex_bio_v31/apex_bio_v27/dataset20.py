"""Reproducible virtual developmental scenes. Labels/teacher text belong to environment only."""
import random,gzip,json,math,itertools,hashlib,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
SHAPES=['мяч','куб','кольцо','крест','звезда','треугольник','овал','ромб','прямоугольник','полумесяц']
COLORS=['красного','зелёного','синего','жёлтого','белого','фиолетового']
DIR=[(-1,0),(1,0),(0,-1),(0,1)]
NAMES=['влево','вправо','вверх','вниз']

def result(xy,action,distance,rule):
 dx,dy=DIR[action];return [round(max(-.8,min(.8,xy[0]+dx*distance*rule)),5),round(max(-.8,min(.8,xy[1]+dy*distance*rule)),5)]

def generate(seed=20026):
 rng=random.Random(seed);groups=list(itertools.product(range(10),range(4),range(10)));rng.shuffle(groups);gs={'train':groups[:320],'dev':groups[320:360],'test':groups[360:]};counts={'train':80000,'dev':10000,'test':10000}
 for split,n in counts.items():
  rr=random.Random(seed+len(split));p=ROOT/f'world20_{split}.jsonl.gz';seen=set();h=hashlib.sha256();types=[0]*4
  with gzip.GzipFile(filename=str(p),mode='wb',mtime=0) as out:
   for i in range(n):
    s,a,o=gs[split][i%len(gs[split])];kind=i%4;cs,co=rr.sample(range(6),2);sx,sy=[round(rr.uniform(-.55,.55),5) for _ in range(2)];xy=[round(rr.uniform(-.55,.55),5) for _ in range(2)];d=round(rr.uniform(.08,.38),5);rule=1 if kind!=3 or rr.random()<.5 else -1;end=result(xy,a,d,rule);actual=NAMES[a if rule==1 else a^1];a2=rr.randrange(4);d2=round(rr.uniform(.08,.38),5);end2=result(end,a2,d2,rule);actual2=NAMES[a2 if rule==1 else a2^1];size=[round(rr.uniform(.13,.30),5) for _ in range(2)]
    subj=f'{SHAPES[s]} {COLORS[cs]} цвета';obj=f'{SHAPES[o]} {COLORS[co]} цвета';prefix=f'На экране два предмета: {subj} и {obj}.'
    if kind==0:teacher=prefix;question='Как называется второй предмет?';answer=SHAPES[o]
    elif kind==1:teacher=f'{prefix} Второй предмет движется {actual}.';question='Куда движется второй предмет?';answer=actual
    elif kind==2:teacher=f'{prefix} Сначала второй предмет движется {actual}, затем {actual2}.';question='Куда он движется после первого перемещения?';answer=actual2
    else:teacher=f'{prefix} Команда: {NAMES[a]}. Второй предмет движется {actual}.';question='Совпало ли движение с командой?';answer='да' if rule==1 else 'нет'
    row={'id':f'{split}-{i:06d}','seed':rr.getrandbits(63),'task':kind,'shapes':[s,o],'colors':[cs,co],'size':size,'first_xy':[sx,sy],'object_xy':xy,'action':a,'distance':d,'rule':rule,'next_xy':end,'action2':a2,'distance2':d2,'next2_xy':end2,'teacher':teacher,'question':question,'answer':answer}
    raw=(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode();out.write(raw);h.update(raw);types[kind]+=1
  yield split,{'episodes':n,'heldout_combinations':len(gs[split]),'tasks':types,'uncompressed_sha256':h.hexdigest(),'file':p.name,'combination_list':gs[split]}

def render(row,step=0,n=32):
 """RGB observation only. No IDs/answers in the returned sensor tensor."""
 pal=np.array([[1,.1,.1],[.1,1,.1],[.1,.1,1],[1,1,.1],[1,1,1],[.7,.2,1]],np.float32);canvas=np.zeros((n,n,3),np.float32);y,x=np.mgrid[-1:1:complex(n),-1:1:complex(n)]
 for j in range(2):
  pos=row['first_xy'] if j==0 else row[['object_xy','next_xy','next2_xy'][step]];u=(x-pos[0])/row['size'][j];v=(y-pos[1])/row['size'][j];r=np.hypot(u,v);a=np.abs(u);b=np.abs(v);k=row['shapes'][j]
  q=[1-r,1-np.maximum(a,b),np.minimum(1-r,r-.55),np.maximum(np.minimum(.3-a,1-b),np.minimum(1-a,.3-b)),.77+.23*np.cos(5*np.arctan2(v,u))-r,np.minimum(v+1,np.minimum(1-v,(1-v)*.58-a)),1-np.hypot(u*.7,v*1.2),1-a-b,1-np.maximum(a*.7,b*1.25),np.minimum(1-r,np.hypot(u-.45,v)-.85)][k]
  mask=np.clip(q*n*.25+.5,0,1)[...,None];canvas=canvas*(1-mask)+mask*pal[row['colors'][j]]
 return canvas

if __name__=='__main__':
 manifest=dict(generate());comb={k:set(map(tuple,v['combination_list'])) for k,v in manifest.items()};assert not comb['train']&comb['dev'] and not comb['train']&comb['test'] and not comb['dev']&comb['test'];assert sum(x['episodes'] for x in manifest.values())==100000
 # Stream validation of counts, physics and observation shape on representative records.
 for split,d in manifest.items():
  ids=set();n=0
  with gzip.open(ROOT/d['file'],'rt') as f:
   for l in f:
    r=json.loads(l);assert (r['shapes'][0],r['action'],r['shapes'][1]) in comb[split];assert r['next_xy']==result(r['object_xy'],r['action'],r['distance'],r['rule']);assert r['next2_xy']==result(r['next_xy'],r['action2'],r['distance2'],r['rule']);assert r['id'] not in ids;ids.add(r['id']);n+=1
    if n%1000==1:
     for s in range(3):assert render(r,s).shape==(32,32,3) and np.isfinite(render(r,s)).all()
  assert n==d['episodes']
 (ROOT/'dataset_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');print({k:{'n':v['episodes'],'combinations':v['heldout_combinations'],'tasks':v['tasks']} for k,v in manifest.items()})
