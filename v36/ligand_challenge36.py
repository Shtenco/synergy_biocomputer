"""33 receptor-class and 22 ligand field perturbation test; no measured-tissue claim."""
import ctypes as ct,json,time,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'engine'))
from bench import Brain,F
b=Brain(10000,3563,4);b.lib.configure(0,1);b.lib.configure36.argtypes=[ct.c_int,ct.c_float];b.lib.configure36(2,0)
for n in ['receptors_audit36','profiles36','audit36']:
 f=getattr(b.lib,n);f.argtypes=[F];f.restype=None
b.lib.ligand36.argtypes=[ct.c_int,ct.c_int,ct.c_float];b.lib.ligand36.restype=ct.c_int
p=np.empty((10000,154),np.float32);b.lib.profiles36(p)
base=np.array([.08,.03,.04,.04,.03,.02,.08,.015,.01,.01,.01,.01,.01,.01,.015,.01,.01,.01,.35,.15,.02,.02])
fields=['ACh','DA','NE','5HT','Histamine','ATP','Adenosine','Endocannabinoid','NO','SST','VIP','NPY','CCK','Opioid','Orexin','Oxytocin','Vasopressin','SubstanceP','D_serine','Glycine','Glutamate','GABA'];table=json.loads(Path('receptors36.json').read_text())
for f in range(22):
 for d,dose in enumerate([.1,.2,.4,.8]):assert b.lib.ligand36(f*4+d,f,float(base[f]+dose))==0
b.advance(steps=300);rx=np.empty((10000,33),np.float32);b.lib.receptors_audit36(rx);a=np.empty((10000,11),np.float32);b.lib.audit36(a)
rows=[]
for j,r in enumerate(table):
 f=fields.index(r['ligand']);v=rx[f*400:(f+1)*400,j].reshape(4,100);means=v.mean(axis=1);rows.append(dict(receptor=r['name'],ligand=r['ligand'],activation_means=means.tolist(),positive_all=bool((v>0).all()),monotonic_mean=bool((np.diff(means)>0).all()),sampled_cells=400))
# All-cell challenge without ligand injections; reset before each amplitude.
levels=[0,5,10,20,30];responses=[];spikes=[]
for level in levels:
 b.lib.reset_probe();x=np.full(10000,level,np.float32);r=b.advance(x[:5000],x[5000:],steps=40);b.advance(steps=60);spikes.append(r);responses.append(int(np.count_nonzero(r)))
b.lib.audit36(a);out=dict(cells=10000,mode=2,fields=22,receptor_classes=33,receptor_rows=rows,positive_classes=sum(x['positive_all'] for x in rows),monotone_classes=sum(x['monotonic_mean'] for x in rows),unique_full_profiles=int(np.unique(p,axis=0).shape[0]),profiles_shape=list(p.shape),finite_profiles=int(np.isfinite(p).all(axis=1).sum()),finite_final_cell_rows=int(np.isfinite(a).all(axis=1).sum()),ionic_limit_events=int(a[:,3].sum()),invalid_compartment_steps=int(a[:,2].sum()),levels=levels,responses=responses,physical=b.summary());Path('ligand_challenge36.json').write_text(json.dumps(out,indent=2)+'\n');np.savez_compressed('ligand_challenge36.npz',profiles=p,occupancy_change=rx,audit=a,levels=levels,spike_counts=np.array(spikes));print(json.dumps({k:v for k,v in out.items() if k!='receptor_rows'},indent=2),flush=True)
