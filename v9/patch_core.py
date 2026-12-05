"""Local burst-triggered depression and checkpointed conductance, preserving V8 solver."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def generate():
    src=ROOT.parent/'APEX_BIO_V8'/'bio_fast_core.py'
    if not src.exists(): src=ROOT.parent/'v8'/'bio_fast_core.py'
    s=src.read_text()
    def rep(a,b):
        nonlocal s
        assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
    rep('fast_max,erase_at):','fast_max,erase_at,fast_initial,depression,burst_gap):')
    rep('fast=np.zeros(E);fast_last=np.zeros(E);fast_pre=np.zeros(E);fast_pre_last=np.zeros(E)','fast=fast_initial.copy();fast_last=np.zeros(E);fast_pre=np.zeros(E);fast_pre_last=np.zeros(E);burst_last=np.full(E,-1e6)')
    rep('                if writing:\n                    fast_pre[e]=','''                if writing:
                    # Local transmitter-triggered depression at the beginning of a new burst.
                    if rel>0 and t-burst_last[e]>burst_gap:
                        fast[e]*=(1.-depression)
                    if rel>0:burst_last[e]=t
                    fast_pre[e]=''')
    rep('fast_max=20.,erase_at=-1.):','fast_max=20.,erase_at=-1.,fast_initial=None,depression=0.,burst_gap=40.):')
    rep('    if not (dt>0', '''    if fast_initial is None:fast_initial=np.zeros(len(net['edges']))
    fast_initial=np.asarray(fast_initial,dtype=np.float64)
    if fast_initial.shape!=fastmask.shape or not np.isfinite(fast_initial).all() or np.any(fast_initial<0) or np.any(fast_initial>fast_max) or np.any(fast_initial[~fastmask]!=0):raise ValueError('invalid initial conductance')
    if not 0<=depression<=1 or burst_gap<=0:raise ValueError('invalid depression parameters')
    if not (dt>0''')
    rep('fast_tau,fast_max,erase_at)\n    names=', 'fast_tau,fast_max,erase_at,fast_initial,depression,burst_gap)\n    names=')
    (ROOT/'bio_rewrite_core.py').write_text(s)
if __name__=='__main__':generate()
