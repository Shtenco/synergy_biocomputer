import json
from pathlib import Path
R=Path(__file__).resolve().parent
runs={p.name:json.loads(p.read_text())['summary'] for p in sorted(R.glob('run_*.json'))}
base={k:[v for f,v in runs.items() if f.startswith(f'run_{k}_') and f.endswith('_overwrite_False_0.1_100.0_1.json')] for k in (202,203,204)}
assert all(len(v)==2 for v in base.values())
cp=json.loads((R/'checkpoint_results.json').read_text());regional=json.loads((R/'regional_results.json').read_text());eq=json.loads((R/'equivalence.json').read_text())
main={}
for dep in ('0.0','0.95'):
    vals=[runs[f'run_{k}_{dep}_overwrite_False_0.1_100.0_1.json'] for k in (202,203,204)]
    main[dep]={key:sum(v[key] for v in vals) for key in vals[0] if key!='finite'};main[dep]['finite']=all(v['finite'] for v in vals)
s=dict(main=main,runs=runs,checkpoint=dict(episodes=len(cp),initial_correct=sum(sum(x['before']) for x in cp),updated_correct=sum(x['updated_correct'] for x in cp),unchanged_correct=sum(x['other_correct'] for x in cp),roundtrip_equal=sum(x['roundtrip_equal'] for x in cp),invalid=sum(x['invalid'] for x in cp),finite=all(x['finite'] for x in cp)),regional=regional,equivalence=eq)
(R/'summary.json').write_text(json.dumps(s,indent=2));print(main,s['checkpoint'])
