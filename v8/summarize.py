"""Summarize completed runs; do not count incomplete logs or pilots."""
from pathlib import Path
from collections import defaultdict
import json,math
ROOT=Path(__file__).resolve().parent

def collect():
    runs=[];totals=defaultdict(lambda:dict(n=0,dendritic_correct=0,spike_correct=0,unique_spike_correct=0,invalid=0,finite=True,seeds=[]))
    for p in sorted(ROOT.glob('binding_*.json')):
        r=json.loads(p.read_text());rows=r['rows'];assert r['count']==len(rows)
        assert len({(tuple(x['mapping']),tuple(x['order']),x['query'],tuple(x['distractors'])) for x in rows})==len(rows)
        z=totals[f"{r['mode']}_{r['delay']:g}ms"];z['n']+=len(rows);z['dendritic_correct']+=sum(x['correct'] for x in rows);z['spike_correct']+=sum(x['spike_correct'] for x in rows);z['unique_spike_correct']+=sum(x['pure_spike_correct'] for x in rows);z['invalid']+=sum(x['invalid'] for x in rows);z['finite'] &= all(x['finite'] for x in rows);z['seeds'].append(r['seed']);runs.append({k:v for k,v in r.items() if k!='rows'})
    regional=[]
    for p in sorted(ROOT.glob('regional_102_*.json')):
        rows=json.loads(p.read_text());r=rows[0]
        regional.append(dict(neurons=r['neurons'],contacts=r['contacts'],mode=r['mode'],n=len(rows),dendritic_correct=sum(x['correct'] for x in rows),unique_spike_correct=sum(x['pure_spike_correct'] for x in rows),invalid=sum(x['invalid'] for x in rows),spike_total=sum(x['spike_total'] for x in rows),arrivals=sum(x['arrivals'] for x in rows),output_spikes=[x['spikes'] for x in rows]))
    eq=json.loads((ROOT/'equivalence.json').read_text());assert all(eq.values())
    paired=[]
    for s in (102,103,104):
        group=[json.loads((ROOT/f'binding_{s}_{m}_90.json').read_text()) for m in ('full','fixed','erase')]
        def ids(r):return [(x['mapping'],x['order'],x['query'],x['distractors']) for x in r['rows']]
        assert ids(group[0])==ids(group[1])==ids(group[2]);paired.append(s)
    result=dict(version='V8',equivalence_variables=len(eq),binding_runs=runs,binding_aggregate=dict(totals),regional=regional,paired_seeds=paired,pilots_excluded=True,total_completed_binding_episodes=sum(x['n'] for x in totals.values()),total_completed_regional_episodes=sum(x['n'] for x in regional))
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='binding_runs'},indent=2))
if __name__=='__main__':collect()
