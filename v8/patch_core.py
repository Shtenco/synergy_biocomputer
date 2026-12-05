"""V8 event-local fast Hebbian conductance, added to the V3 scaled solver."""
from pathlib import Path
import hashlib, os
ROOT=Path(__file__).resolve().parent

def generate():
    src=Path(os.environ.get('BIO_V3',ROOT.parent/'APEX_BIO_V3'))/'bio_scaled_core.py'
    if not src.exists():src=ROOT.parent/'v3'/'bio_scaled_core.py'
    s=src.read_text(); original=s
    def rep(a,b):
        nonlocal s
        assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
    rep('forced,noise_seed):','forced,noise_seed,fastmask,write_windows,fast_gain,fast_tau,fast_max,erase_at):')
    rep('    invalid=0\n','''    # Added fast conductance (nS) and presynaptic arrival trace.
    fast=np.zeros(E);fast_last=np.zeros(E);fast_pre=np.zeros(E);fast_pre_last=np.zeros(E)
    invalid=0
''')
    rep('        t=step*dt;slot=step%Q','''        t=step*dt;slot=step%Q
        writing=False
        for wi in range(len(write_windows)):
            if write_windows[wi,0]<=t<write_windows[wi,1]:writing=True
        if erase_at>=0 and step==int(round(erase_at/dt)):
            fast[:]=0.;fast_pre[:]=0.
''')
    rep('            amp=weights[e]*rel','''            if fastmask[e]:
                fast[e]*=math.exp(-(t-fast_last[e])/fast_tau);fast_last[e]=t
                if writing:
                    fast_pre[e]=fast_pre[e]*math.exp(-(t-fast_pre_last[e])/12.)+rel
                    fast_pre_last[e]=t
            amp=(weights[e]+fast[e])*rel''')
    rep('                # Slow activity-dependent local chemical source proxies; not stoichiometric secretion.','''                if writing and fast_gain>0:
                    for pp in range(inptr[i],inptr[i+1]):
                        ee=inidx[pp]
                        if fastmask[ee]:
                            fast[ee]*=math.exp(-(t-fast_last[ee])/fast_tau);fast_last[ee]=t
                            trace=fast_pre[ee]*math.exp(-(t-fast_pre_last[ee])/12.)
                            fast[ee]+=fast_gain*trace*(1.-fast[ee]/fast_max)
                            fast[ee]=clip(fast[ee],0.,fast_max)
                # Slow activity-dependent local chemical source proxies; not stoichiometric secretion.''')
    rep('    return spike,vhist,cahist,khist,fhist,ahist,ghist,ohist,ihist,weights,initial,resource,util,peak,vmin,spcount,arrivals,success,totalrelease,invalid,gap_abs,glu_uptake,k_uptake,spine_ca,tag,release_trace','''    for e in range(E):
        fast[e]*=math.exp(-max(0.,duration-fast_last[e])/fast_tau)
    return spike,vhist,cahist,khist,fhist,ahist,ghist,ohist,ihist,weights,initial,resource,util,peak,vmin,spcount,arrivals,success,totalrelease,invalid,gap_abs,glu_uptake,k_uptake,spine_ca,tag,release_trace,fast''')
    rep('forced=None,noise_seed=1234):','forced=None,noise_seed=1234,fastmask=None,write_windows=None,fast_gain=10.,fast_tau=2500.,fast_max=20.,erase_at=-1.):')
    rep('    if forced is None:forced=np.zeros((0,2))','''    if forced is None:forced=np.zeros((0,2))
    if fastmask is None:fastmask=np.zeros(len(net['edges']),np.bool_)
    if write_windows is None:write_windows=np.zeros((0,2))
    fastmask=np.asarray(fastmask,dtype=np.bool_);write_windows=np.asarray(write_windows,dtype=np.float64).reshape(-1,2)
    if fastmask.shape!=(len(net['edges']),) or fast_gain<0 or fast_tau<=0 or fast_max<=0:raise ValueError('invalid fast plasticity configuration')
''')
    rep('field_end,forced,noise_seed)','field_end,forced,noise_seed,fastmask,write_windows,fast_gain,fast_tau,fast_max,erase_at)')
    rep("spine_ca tag release_trace'.split()","spine_ca tag release_trace fast'.split()")
    (ROOT/'bio_fast_core.py').write_text(s)
    return hashlib.sha256(original.encode()).hexdigest(),hashlib.sha256(s.encode()).hexdigest()
if __name__=='__main__':print(generate())
