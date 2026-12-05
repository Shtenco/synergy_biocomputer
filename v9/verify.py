import json,sys
import numpy as np
from overwrite import ROOT,build,core,KEY,VAL
import bio_fast_core as v8
net,mask=build(211);inj=np.zeros((100,3,4));inj[KEY[1],0]=[0,5,33,780.];inj[VAL[2],1]=[0,17,45,1000.];inj[KEY[1],2]=[0,100,135,780.]
res={}
for noise in (False,True):
    kw=dict(dt=.1,duration=160,background=0,stim=False,learning=False,stochastic=noise,noise_seed=300,seed=300,inj=inj,fastmask=mask,write_windows=np.array([[5.,50.]]),fast_gain=16.,fast_tau=3000.,fast_max=25.)
    a=v8.simulate(net,**kw);b=core.simulate(net,**kw,depression=0.);res[str(noise)]={k:bool(np.array_equal(a[k],b[k])) for k in a if k!='seconds'};assert all(res[str(noise)].values())
(ROOT/'equivalence.json').write_text(json.dumps(res,indent=2));print({k:sum(v.values()) for k,v in res.items()})
