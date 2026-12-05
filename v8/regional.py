"""V8 regional physical relay: sensory -> thalamus -> hippocampal fast synapse -> PFC.
V7's ten-region connectivity is retained. Codes and relay contacts are designed.
"""
import json,sys,os,time
from pathlib import Path
import numpy as np
from binding import ROOT,V3,KEY,VAL,DIS,episode,cases
from scale import build
REGIONS=['sensory','phonological','lexical','semantic','hippocampus','prefrontal','thalamus','basal_ganglia','cerebellum','modulation']
LINKS=[(0,6),(6,1),(1,2),(2,3),(3,4),(4,5),(5,7),(7,6),(1,8),(8,5),(5,9),(9,4),(3,5)]

def regional_net(seed,columns=1,relay=16.,column=0):
    net,b=build(10*columns,seed);net['edges']=net['edges'][:-b].copy();rng=np.random.default_rng(seed+99);extra=[]
    links=[(a+10*k,c+10*k) for k in range(columns) for a,c in LINKS]+[(6+10*k,6+10*(k+1)) for k in range(columns-1)]+[(6+10*(k+1),6+10*k) for k in range(columns-1)]
    for a,c in links:
        for target in range(56,64):
            for source in rng.choice(np.arange(56,64),4,replace=False):extra.append((a*100+source,c*100+target,1,4.,.35,350.,80.,2.))
    # All four regional interfaces are actual compartmental neurons, not external banks.
    k=KEY+1000*column;v=VAL+400+1000*column;th=KEY+600+1000*column;out=VAL+500+1000*column;d=DIS+1000*column
    for a,c in ((k,th),(v,out)):
        for i in range(3):
            for x in a[i]:
                for y in c[i]:extra.append((x,y,0,relay,.45,160.,40.,2.))
    net['edges']=np.concatenate([net['edges'],np.asarray(extra)]);first=len(net['edges']);extra=[]
    for x in th.ravel():
        for y in v.ravel():extra.append((x,y,1+int(x%2),.15,.45,160.,40.,2.))
    net['edges']=np.concatenate([net['edges'],np.asarray(extra)]);mask=np.arange(len(net['edges']))>=first
    return net,mask,k,v,d,out

def trial(seed,columns,mapping,order,query,ds,mode='full',relay=16.,tonic=120.,column=0):
    net,mask,k,v,d,out=regional_net(seed,columns,relay,column)
    r=episode(net,mask,mapping,order,query,ds,gain=0. if mode=='fixed' else 16.,maxg=25.,delay=90.,erase=mode=='erase',key_cells=k,val_cells=v,dis_cells=d,out_cells=out,tonic=tonic)
    r.update(seed=seed,columns=columns,neurons=len(net['ty']),compartments=len(net['ty'])*5,contacts=len(net['edges']),fast_contacts=int(mask.sum()),mode=mode,relay=relay,tonic=tonic,column=column,mapping=list(mapping),order=list(order),query=query,distractors=list(ds));return r

if __name__=='__main__':
    args=sys.argv[1:]
    if args==['pilot']:
        rows=[]
        for relay in (12.,16.,20.):
            for tonic in (0.,120.):
                r=trial(101,1,(1,2,0),(0,1,2),1,(0,1,1,0),relay=relay,tonic=tonic);print(r,flush=True);rows.append(r)
        (ROOT/'regional_pilot.json').write_text(json.dumps(rows,indent=2))
    else:
        rows=[]
        for spec in args:
            seed,columns,mode,count,relay,tonic=spec.split(':');seed=int(seed);columns=int(columns);count=int(count)
            for mp,order,q,ds in cases(seed+876543,count if count%9==0 else 9)[:count]:
                r=trial(seed,columns,mp,order,q,ds,mode,float(relay),float(tonic),column=columns-1);rows.append(r);print({k:v for k,v in r.items() if k!='fast'},flush=True)
        (ROOT/('regional_'+args[0].replace(':','_')+'.json')).write_text(json.dumps(rows,indent=2))
