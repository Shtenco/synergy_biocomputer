"""Modular scaling of unchanged five-compartment V2 electrical solver."""
import json
from pathlib import Path
import numpy as np
import bio100_v2 as original

def patch_core():
    p=Path(__file__).with_name('bio100_v2.py');src=p.read_text()
    assert 'Z=10;F=22' in src and src.count('if z>=5:')==2 and src.count('if z<5:')==2
    src=src.replace('Z=10;F=22','Z=int(zones.max())+1;F=22').replace('if z>=5:','if z%10>=5:').replace('if z<5:','if z%10<5:').replace('np.zeros((100,1,4))','np.zeros((len(net[\'ty\']),1,4))')
    p.with_name('bio_scaled_core.py').write_text(src)

def build(modules,seed=100):
    rng=np.random.default_rng(seed);base=original.build(seed);net={}
    for k in ('ty','cap','volume','axial','g','expr'):
        net[k]=np.concatenate([base[k].copy() for _ in range(modules)])
    net['xyz']=np.concatenate([base['xyz']+np.array([m*300,0,0]) for m in range(modules)])
    net['zones']=np.concatenate([base['zones']+10*m for m in range(modules)])
    net['receptor']=base['receptor'].copy();edges=[];gaps=[];bridges=[]
    for m in range(modules):
        e=base['edges'].copy();e[:,:2]+=100*m;edges.append(e)
        g=base['gaps'].copy();g[:,:2]+=100*m;gaps.append(g)
        if m:
            for a,b in ((m-1,m),(m,m-1)):
                for _ in range(20):
                    pre=a*100+int(rng.integers(56,72));post=b*100+int(rng.integers(0,56))
                    bridges.append((pre,post,2,2.4,.30,350.,80.,3.0))
    net['edges']=np.concatenate(edges+[np.array(bridges).reshape(-1,8)]);net['gaps']=np.concatenate(gaps)
    return net,len(bridges)

def main():
    patch_core();import bio_scaled_core as core
    base=original.build(100);kw=dict(dt=.1,duration=40,background=0,stim=False,learning=False,stochastic=False)
    inj=np.zeros((100,1,4));inj[36:52,0,:]=[0,5,35,550]
    x=original.simulate(base,inj=inj,**kw);y=core.simulate(base,inj=inj,**kw)
    eq={k:bool(np.array_equal(x[k],y[k])) for k in ('spike','v','ca','ko','fields','atp','weights','ion_current')}
    assert all(eq.values());rows=[];out=Path('scale_results.json')
    for m in (1,10,100):
        net,b=build(m);inj=np.zeros((100*m,1,4));inj[np.arange(m)*100+36,0,:]=[0,5,45,550]
        r=core.simulate(net,inj=inj,dt=.1,duration=60,background=0,stim=False,learning=True,stochastic=False)
        row=dict(neurons=100*m,compartments=500*m,zones=int(net['zones'].max())+1,contacts=len(net['edges']),bridges=b,gaps=len(net['gaps']),duration_ms=60,dt_ms=.1,spikes=int(r['spike'].sum()),arrivals=int(r['arrivals']),invalid=int(r['invalid']),finite=bool(np.isfinite(r['v']).all()),peak_mV=float(r['peak'].max()),min_mV=float(r['vmin'].min()),seconds=float(r['seconds']),changed_contacts=int(np.count_nonzero(np.abs(r['weights']-r['initial'])>1e-9)),active_neurons=int(np.count_nonzero(r['spcount'])))
        assert row['finite'] and row['invalid']==0
        rows.append(row);print(row,flush=True);del r
        out.write_text(json.dumps(dict(original_equivalence=eq,runs=rows),indent=2))
    net,b=build(10);inj=np.zeros((1000,1,4));inj[56:72,0,:]=[0,5,65,1100]
    kw=dict(inj=inj,dt=.1,duration=80,background=0,stim=False,learning=False,stochastic=False)
    x=core.simulate(net,**kw);net['edges']=net['edges'][:-b].copy();y=core.simulate(net,**kw)
    delta=float(np.max(np.abs(x['v'][:,100:200]-y['v'][:,100:200])))
    d=dict(max_neighbor_voltage_difference_mV=delta,source_spikes=int(x['spcount'][:100].sum()),neighbor_spikes_with=int(x['spcount'][100:200].sum()),neighbor_spikes_without=int(y['spcount'][100:200].sum()),invalid_with=int(x['invalid']),invalid_without=int(y['invalid']))
    out.write_text(json.dumps(dict(original_equivalence=eq,runs=rows,bridge_intervention=d),indent=2));print(d,flush=True)

if __name__=='__main__':main()
