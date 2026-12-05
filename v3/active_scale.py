"""Stronger full-HH stress test; not language training."""
import json,time
from pathlib import Path
import numpy as np
from scale import build,patch_core
patch_core()
import bio_scaled_core as core

def trial(m,duration=120,bridge=True):
    net,b=build(m);initial=net['edges'][:,3].copy()
    if not bridge and b:net['edges']=net['edges'][:-b].copy();initial=initial[:-b]
    inj=np.zeros((m*100,1,4));idx=(np.arange(m)[:,None]*100+np.arange(36,44)[None,:]).ravel();inj[idx,0,:]=[0,5,duration-10,750]
    r=core.simulate(net,inj=inj,dt=.1,duration=duration,background=0,stim=False,learning=True,stochastic=False)
    return dict(neurons=m*100,duration_ms=duration,bridges=bool(bridge),contacts=len(initial),spikes=int(r['spike'].sum()),arrivals=int(r['arrivals']),active=int(np.count_nonzero(r['spcount'])),changed_contacts=int(np.count_nonzero(abs(r['weights']-initial)>1e-9)),invalid=int(r['invalid']),finite=bool(np.isfinite(r['v']).all()),seconds=float(r['seconds']))
if __name__=='__main__':
    rows=[]
    for m,d,b in [(1,200,True),(10,200,True),(10,200,False),(100,120,True)]:
        row=trial(m,d,b);rows.append(row);print(row,flush=True);Path('active_scale.json').write_text(json.dumps(rows,indent=2))
