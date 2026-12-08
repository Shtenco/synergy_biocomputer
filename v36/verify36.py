"""Independently score recorded words, actions, outcomes and receptor diagnostics."""
import json, sys
from collections import deque
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('evidence')

def expected(edges,s,g):
    distance={g:0};q=deque([g])
    while q:
        v=q.popleft()
        for (u,a),w in edges.items():
            if v==w and u not in distance:distance[u]=distance[v]+1;q.append(u)
    opts=[a for (u,a),v in edges.items() if u==s and s!=g and s in distance and distance.get(v,999)==distance[s]-1]
    assert len(opts)<=1
    if not opts:return [],[],[]
    a=opts[0];t=edges[s,a];return [0,1+a,3,4+t],[2*s+a],[t]

out={}
for f in sorted(root.glob('v36_*.json')):
    x=json.loads(f.read_text());assert x['cells']==10000 and x['physical']['invalid_compartment_steps']==0
    edges={(s,a):t for s,a,t in x['edges']};report={}
    for mode,v in x['runs'].items():
        n=0;assert len(v['rows'])==len(x['queries'])
        for (s,g),r in zip(x['queries'],v['rows']):
            gold,sel,pred=expected(edges,s,g);assert (r['s'],r['goal'])==(s,g) and r['expected']==gold
            yes=r['token_ids']==gold and len(set(r['times']))==len(r['times']) and r['selected']==sel and r['predicted']==pred
            assert bool(r['strict'])==yes;n+=yes
        assert n==v['correct'] and len(v['rows'])==v['n'];report[mode]=[n,v['n']]
    out[f.name]=report
    if 'all_cell' in x:
        a=x['all_cell'];assert a['responded']==a['finite_audit_rows']==10000 and a['new_responded']==3000 and a['ionic_limit_events']==a['invalid_compartment_steps']==0
x=json.loads((root/'ligand_challenge36.json').read_text());z=np.load(root/'ligand_challenge36.npz',allow_pickle=False);a=z['profiles'];rx=z['occupancy_change'];assert a.shape==(10000,154) and rx.shape==(10000,33) and np.isfinite(a).all() and np.unique(a,axis=0).shape[0]==10000
fields=['ACh','DA','NE','5HT','Histamine','ATP','Adenosine','Endocannabinoid','NO','SST','VIP','NPY','CCK','Opioid','Orexin','Oxytocin','Vasopressin','SubstanceP','D_serine','Glycine','Glutamate','GABA']
for j,r in enumerate(x['receptor_rows']):
    i=fields.index(r['ligand']);sample=rx[i*400:(i+1)*400,j].reshape(4,100);assert (sample>0).all() and (np.diff(sample.mean(axis=1))>0).all();assert np.allclose(sample.mean(axis=1),r['activation_means'])
assert x['responses']==[int(np.count_nonzero(y)) for y in z['spike_counts']] and x['responses'][-1]==10000 and x['ionic_limit_events']==x['invalid_compartment_steps']==0
out['ligand_challenge36']={'unique_profiles':10000,'positive_monotone_classes':33,'stimulated_responded':10000}
print(json.dumps(out,indent=2,ensure_ascii=False))
