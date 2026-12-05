"""Additional fixed-parameter tests. Results saved after each completed condition."""
from binding import build,episode,cases,ROOT
import json,time

def run(seed,mode,delay,count):
    net,mask=build(seed);rows=[];start=time.perf_counter()
    for k,(mp,order,q,ds) in enumerate(cases(seed+123456,count,duplicates=mode in ('duplicates','duplicate_fixed'))):
        row=episode(net,mask,mp,order,q,ds,gain=0. if mode in ('fixed','duplicate_fixed') else 16.,maxg=25.,delay=delay,tau=35. if mode=='short' else 3000.,stochastic=mode=='noise',dt=.05 if mode=='fine' else .1,seed=1234+k,erase=mode=='erase');row.update(mapping=list(mp),order=list(order),query=q,distractors=list(ds));rows.append(row)
    result=dict(seed=seed,mode=mode,delay=delay,contacts=len(net['edges']),plastic_contacts=int(mask.sum()),count=len(rows),accuracy=sum(r['correct'] for r in rows)/len(rows),spike_accuracy=sum(r['spike_correct'] for r in rows)/len(rows),pure_spike_accuracy=sum(r['pure_spike_correct'] for r in rows)/len(rows),invalid=sum(r['invalid'] for r in rows),elapsed=time.perf_counter()-start,rows=rows)
    (ROOT/f'binding_{seed}_{mode}_{delay:g}.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='rows'},flush=True)
if __name__=='__main__':
    import sys
    for spec in sys.argv[1:]:
        seed,mode,delay,count=spec.split(':');run(int(seed),mode,float(delay),int(count))
