"""One column of the V8 full 1000-cell directed circuit, overwritten within continuous simulation."""
import json,sys,argparse
from overwrite import ROOT,protocol,make_cases
from regional import regional_net
parser=argparse.ArgumentParser();parser.add_argument("--count",type=int,default=1);args=parser.parse_args()
rows=[]
for seed in (102,):
    net,mask,k,v,d,out=regional_net(seed,columns=1,relay=16.)
    for j,c in enumerate(make_cases(seed+9001,3)[:args.count]):
        for dep in (0.,.95):
            r=protocol(net,mask,*c,depression=dep,seed=200+j,key_cells=k,val_cells=v,out_cells=out,tonic=0.)
            r.update(topology=seed,neurons=len(net['ty']),contacts=len(net['edges']));rows.append(r)
            (ROOT/'regional_results.json').write_text(json.dumps(rows,indent=2));print(j,dep,[(q['target'],q['spikes'],q['correct']) for q in r['queries']],r['invalid'],flush=True)
