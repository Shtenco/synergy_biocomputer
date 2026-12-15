"""Trusted same-ABI integrated graph checkpoint and physical replay test."""
import ctypes as ct,hashlib,json,os
import numpy as np
from bench import D

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def checkpoint(g,visual,scene,case,folder):
    folder.mkdir(exist_ok=False);l=g.lib
    funcs={'base.bin':('save_state','load_state'),'graph.bin':('save_graph37','load_graph37'),'chem.bin':('save_chem38','load_chem38')}
    for pair in funcs.values():
        for name in pair:
            f=getattr(l,name);f.argtypes=[ct.c_char_p];f.restype=ct.c_int
    l.audit_chem38.argtypes=[D,D];l.audit_chem38.restype=ct.c_int
    for name,(save,load) in funcs.items():assert getattr(l,save)(os.fsencode(folder/name))==0
    hashes={name:sha(folder/name) for name in funcs};manifest={'files':hashes,'cells':g.n,'time_ms':g.b.summary()['simulated_ms']}
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    def trajectory():
        g.advance(steps=1500);s=visual(scene(*case),30)+g.advance(steps=160)
        c=np.empty(g.n*3,np.float64);z=np.empty(g.n//100*12,np.float64);assert l.audit_chem38(c,z)==0;p,w=g.export()
        return dict(spikes=s,soma=g.b.soma(),chemical_cells=c,chemical_zones=z,contacts=p,weights=w)
    first=trajectory()
    assert all(sha(folder/name)==h for name,h in hashes.items())
    for name,(save,load) in funcs.items():assert getattr(l,load)(os.fsencode(folder/name))==0
    second=trajectory();equal={k:bool(np.array_equal(first[k],second[k])) for k in first};assert all(equal.values()),equal
    assert g.b.summary()['invalid_compartment_steps']==0
    result=dict(scope=__doc__,case=case,manifest=manifest,arrays=equal,values={k:int(a.size) for k,a in first.items()},physical=g.b.summary());(folder/'replay.json').write_text(json.dumps(result,indent=2)+'\n');print('checkpoint',equal,flush=True)
