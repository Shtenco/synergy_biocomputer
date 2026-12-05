"""Directed region graph on the original five-compartment cells; propagation only."""
import os,sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,os.environ.get('BIO_V3',str(Path(__file__).resolve().parent.parent/'APEX_BIO_V3')))
from scale import build
import bio_scaled_core as core
REGIONS=['sensory','phonological','lexical','semantic','hippocampus','prefrontal','thalamus','basal_ganglia','cerebellum','modulation']
LINKS=[(0,6),(6,1),(1,2),(2,3),(3,4),(4,5),(5,7),(7,6),(1,8),(8,5),(5,9),(9,4),(3,5)]

def trial(seed,g,control=False,dt=.1,columns=1):
    net,b=build(10*columns,seed);net['edges']=net['edges'][:-b].copy();rng=np.random.default_rng(seed+99);extra=[]
    if not control:
        links=[(a+10*k,c+10*k) for k in range(columns) for a,c in LINKS]+[(6+10*k,6+10*(k+1)) for k in range(columns-1)]+[(6+10*(k+1),6+10*k) for k in range(columns-1)]
        for a,c in links:
            for target in range(56,64):
                for source in rng.choice(np.arange(56,64),4,replace=False):
                    extra.append((a*100+source,c*100+target,1,g,.35,350.,80.,2.))
        net['edges']=np.concatenate([net['edges'],np.asarray(extra)])
    inj=np.zeros((1000*columns,1,4));inj[56:64,0,:]=[0,5,65,750]
    r=core.simulate(net,dt=dt,duration=120,background=0,stim=False,learning=False,stochastic=False,inj=inj)
    spikes=r['spike'].reshape(-1,10*columns,100).sum(axis=(0,2));first=[]
    for i in range(10*columns):
        ids=np.flatnonzero(r['spike'][:,i*100:(i+1)*100].any(axis=1));first.append(round(float(ids[0]*dt),3) if len(ids) else None)
    return dict(seed=seed,columns=columns,neurons=1000*columns,dt=dt,g_nS=g,control=control,contacts=len(net['edges']),bridges=len(extra),spikes=[int(x) for x in spikes],first_spike_ms=first,invalid=int(r['invalid']),finite=bool(np.isfinite(r['v']).all()),seconds=r['seconds'])

if __name__=='__main__':
    rows=[]
    for seed,g,control,dt,columns in [(100,0,True,.1,1),(100,4,False,.1,1),(100,8,False,.1,1),(100,12,False,.1,1),(101,8,False,.1,1),(101,0,True,.1,1),(102,8,False,.1,1),(102,0,True,.1,1),(100,8,False,.05,1),(101,12,False,.1,1),(102,12,False,.1,1),(100,12,False,.1,10),(100,0,True,.1,10)]:
        r=trial(seed,g,control,dt,columns);rows.append(r);print(r,flush=True);Path('hh_bridge_results.json').write_text(json.dumps(dict(regions=REGIONS,links=LINKS,runs=rows),indent=2))
