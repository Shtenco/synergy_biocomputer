import json,sys
import numpy as np
from binding import base,fast,build,KEY,ROOT
net,_=build(100);inj=np.zeros((100,1,4));inj[KEY[0],0,:]=[0,5,45,780.]
kw=dict(dt=.1,duration=70,background=0,stim=False,learning=True,stochastic=False,inj=inj)
x=base.simulate(net,**kw);y=fast.simulate(net,**kw)
keys=sorted(set(x)&set(y)-{'seconds'});same={k:bool(np.array_equal(x[k],y[k])) for k in keys};assert all(same.values()),same
print(same);(ROOT/'equivalence.json').write_text(json.dumps(same,indent=2))
