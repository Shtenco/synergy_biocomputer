"""V36: paired 10000-cell speech, distributed physical relay and all-cell challenge."""
import argparse, ctypes as ct, json, os, time
from pathlib import Path
import numpy as np
from probe import teach, add_pause_input, trial
from inner35 import oracle
from bench import F

def add_relay(net):
    direct=net.wordpaths[-10:][1::2]
    new=[]; bank=np.arange(350,500,dtype=np.int32).reshape(5,30)
    for k,groups in enumerate(bank):
        l=net.g.link([net.delaybank[k]],groups.tolist(),3);net.links.append(l);new.append(l)
        l2=net.g.link(groups.tolist(),[net.word[4+k]],4);net.links.append(l2);new.append(l2)
        for g in groups:
            assert net.lib.fixed34(l,int(net.delaybank[k]),int(g),3.,1,3)==0
            assert net.lib.relay29(int(g),l,.4)==0
            assert net.lib.fixed34(l2,int(g),int(net.word[4+k]),3./len(groups),1,4)==0
    return direct,new,bank

def audit(net):
    f=net.lib.audit36;f.argtypes=[F];f.restype=None
    a=np.empty((net.g.n,11),np.float32);f(a);return a

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=3561);p.add_argument('--queries',type=int,default=4);p.add_argument('--mode',choices=['direct','relay','both'],default='both');p.add_argument('--output',type=Path,required=True);p.add_argument('--all-cell',action='store_true');a=p.parse_args();t=time.monotonic()
    net,edges,rng=teach(a.seed);print('trained',net.g.n,time.monotonic()-t,flush=True)
    link=add_pause_input(net)
    queries=[(s,g) for s in range(5) for g in range(5) if len(oracle(edges,s,g))==1];rng.shuffle(queries);queries=queries[:a.queries]
    unreachable=[(s,g) for s in range(5) for g in range(5) if s!=g and not oracle(edges,s,g)];rng.shuffle(unreachable);queries.insert(2,unreachable[0])
    orig=net.wordpaths.copy()
    data=dict(seed=a.seed,cells=net.g.n,hetero=int(os.getenv('BIO_HETERO','1')),gaba_ms=float(os.getenv('BIO_GABA_MS','0')),queries=queries,edges=[[s,a,t] for (s,a),t in edges.items()],runs={})
    def save():
        data['wall_s']=time.monotonic()-t;data['physical']=net.g.b.summary();a.output.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    def run(name):
        rows=trial(net,edges,queries,300,'inhibit',link)
        d=audit(net); data['runs'][name]={'correct':sum(r['strict'] for r in rows),'n':len(rows),'rows':rows,'ever_active_old':int(d[:7000,1].sum()),'ever_active_new':int(d[7000:,1].sum()),'contacts':len(net.g.export()[1])};save();print(name,data['runs'][name]['correct'],len(rows),'active new',data['runs'][name]['ever_active_new'],flush=True)
    if a.mode in ('direct','both'):run('direct')
    if a.mode in ('relay','both'):
        direct,new,bank=add_relay(net)
        # Pause input is a separate diagnostic projection, not the autonomous solution.
        for g in bank.ravel():assert net.lib.fixed34(link,1,int(g),24.,0,1)==0
        net.wordpaths=[l for l in orig if l not in direct]+new;run('relay')
        net.wordpaths=[l for l in orig if l not in direct];run('relay_cut')
        net.wordpaths=[l for l in orig if l not in direct]+new;run('relay_restored')
    if a.all_cell:
        before=audit(net);net.g.reset();net.mode([])
        x=np.full(net.g.n,30,np.float32);r=net.g.b.advance(x[:net.g.n//2],x[net.g.n//2:],steps=40)
        net.g.advance(steps=60);d=audit(net)
        data['all_cell']={'stimulated':len(x),'responded':int(np.count_nonzero(r)),'old_responded':int(np.count_nonzero(r[:7000])),'new_responded':int(np.count_nonzero(r[7000:])),'class_counts':np.bincount(d[:,0].astype(int),minlength=8).tolist(),'unique_density_checksums':len(np.unique(d[:,10])),'invalid_compartment_steps':int(d[:,2].sum()),'ionic_limit_events':int(d[:,3].sum()),'finite_audit_rows':int(np.isfinite(d).all(axis=1).sum()),'soma_mV_range':[float(d[:,4].min()),float(d[:,4].max())],'atp_proxy_min':float(d[:,9].min()),'cells_active_before_challenge':int(before[:,1].sum())};np.savez_compressed(a.output.with_suffix('.npz'),cells=d,challenge_spikes=r);save();print('all_cell',data['all_cell'],flush=True)
if __name__=='__main__':main()
