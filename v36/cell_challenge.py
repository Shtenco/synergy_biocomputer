"""Independent all-cell current clamp challenge. Not experimental tissue calibration."""
import sys,ctypes as ct,json,time,os
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'engine'))
from bench import Brain,F
b=Brain(10000,3561,4);b.lib.configure(0,1);b.lib.configure36.argtypes=[ct.c_int,ct.c_float];b.lib.configure36(1,0);b.lib.audit36.argtypes=[F];b.lib.audit36.restype=None
start=time.monotonic();x=np.zeros(10000,np.float32);levels=[0,5,10,20,30];r=[];firing=[]
for a in levels:
 b.lib.reset_probe();x.fill(a);z=b.advance(x[:5000],x[5000:],steps=40);b.advance(steps=60);r.append(z);d=np.empty((10000,11),np.float32);b.lib.audit36(d);firing.append({'current_model_units':a,'responded':int(np.count_nonzero(z)),'spikes':int(z.sum()),'by_type':[int(np.count_nonzero(z[d[:,0]==k])) for k in range(8)]})
res={'cells':10000,'compartments':80000,'stimulus_ms':4,'recovery_ms':6,'type_counts':np.bincount(d[:,0].astype(int),minlength=8).tolist(),'current_steps':firing,'finite_cell_records':int(np.isfinite(d).all(axis=1).sum()),'ionic_limit_events':int(d[:,3].sum()),'invalid_compartment_steps':int(d[:,2].sum()),'unique_density_checksum_count':int(np.unique(d[:,10]).size),'wall_s':time.monotonic()-start,'physical':b.summary()}
print(json.dumps(res,indent=2));Path('cell_challenge.json').write_text(json.dumps(res,indent=2)+'\n');np.savez_compressed('cell_challenge.npz',records=d,spike_counts=np.array(r),levels=levels)
