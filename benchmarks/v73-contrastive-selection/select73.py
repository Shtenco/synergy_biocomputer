"""Physical competition and signed contrastive readout on full V62 solver.
Reconstruct exported V72 contact weights in a FRESH native state, not its lost
base/bank plastic state. All variants start with same deterministic solver and
same two role cues; no host winner selection during inference. Margin weights
are fitted offline from measured V72 feature spikes, NOT native STDP.
"""
import argparse,ctypes as ct,json,os
from pathlib import Path
import numpy as np
import migrate62 as m
import unify61 as u
from distributed72 import code,atomic

def run(a):
    a.out.mkdir(parents=True,exist_ok=False)
    layout=json.loads((a.src/'layout.json').read_text());plan=json.loads((a.src/'plan.json').read_text());labels=layout['labels'];gs=layout['groups'];prev=np.array(gs['previous']);cur=np.array(gs['current']);mix=np.array(gs['mixed']).ravel();out=np.array(gs['output']);n=len(labels)
    data=np.load(a.src/'contacts.npz');p0,w0=data['contacts'],data['weights'];os.environ['BIO_ENGINE']=str(m.ENG)
    g=m.Graph(3035,60700,u.SEED,4);l=g.lib;I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');F=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    for name,args,ret in [('configure36',[ct.c_int,ct.c_float],None),('configure_chem37',[ct.c_int],ct.c_int),('init31',[ct.c_float],ct.c_int),('enable31',[ct.c_int],None),('fixed34',[ct.c_int,ct.c_int,ct.c_int,ct.c_float,ct.c_int,ct.c_int],ct.c_int),('relay29',[ct.c_int,ct.c_int,ct.c_float],ct.c_int),('graph29_import',[ct.c_int,I,F],ct.c_int)]:
        f=getattr(l,name);f.argtypes=args;f.restype=ret
    l.configure36(2,0);assert l.configure_chem37(1)==0;l.configure(1,1);assert l.init31(.001)==0;l.enable31(1)
    enc=g.link(np.r_[prev,cur],mix,3);rd=g.link(mix,out,3);assert [enc,rd]==layout['links']
    if a.margin:
        W=np.load(a.weights)['W'];assert W.shape==(100,n);assert np.load(a.weights)['labels'].tolist()==labels
        for h in mix:assert l.relay29(int(h),rd,.4)==0
        for i,h in enumerate(mix):
            for j,z in enumerate(out):
                v=float(W[i,j])*a.gain
                if abs(v)<.01:continue
                assert l.fixed34(rd,int(h),int(z),min(abs(v),40),int(v>0),3 if v>0 else 1)==0
    veto=None
    if a.veto:
        veto=g.link(out,out,1)
        for s in out:
            assert l.relay29(int(s),veto,a.relay)==0
            for t in out:
                if s!=t:assert l.fixed34(veto,int(s),int(t),a.veto,0,1)==0
    p1,w1=g.export();mask=p0[:,2]==enc if a.margin else np.ones(len(p0),bool);p=np.ascontiguousarray(np.concatenate([p0[mask],p1]),dtype=np.int32);w=np.ascontiguousarray(np.concatenate([w0[mask],w1]),dtype=np.float32);assert l.graph29_import(len(w),p,w)==0
    pp,ww=g.export();assert len(ww)==len(w)
    def probe(row,kind,cut=False):
        v,t,y=row;g.reset();l.f27_enable(1);l.f27_link_enable(enc,int(not cut));l.f27_link_enable(rd,1)
        if veto is not None:l.f27_link_enable(veto,1)
        fc=np.zeros(100,int);wc=np.zeros(n,int);trace=[]
        for step in range(5,a.steps+1,5):
            cue=prev[code(v,'prev',10,3)] if step<=30 and v is not None else cur[code(t,'cur',10,3)] if 30<step<=60 and t is not None else []
            sp=g.advance(cue,5);cc=sp[g.e[mix]].sum(1).astype(int);oo=sp[g.e[out]].sum(1).astype(int);fc+=cc;wc+=oo;trace.append([step,cc.tolist(),oo.tolist()])
        hit=np.flatnonzero(wc>=4).tolist();rank=sorted(hit,key=lambda j:(-wc[j],labels[j]));mx=wc.max();first=[labels[j] for j in rank if wc[j]==mx];r=dict(kind=kind,pair=[v,t],target=y,top1=labels[rank[0]] if rank else None,unique_top1=(len(first)==1 and first[0]==y),exact=[labels[j] for j in rank]==([y] if y else []),candidates=len(rank),counts={labels[j]:int(wc[j]) for j in rank},ties=first,feature_hits=np.flatnonzero(fc>=4).tolist(),trace=trace);return r
    if a.group=='tune':trials=[(z,'tune',False) for z in plan['train'][:6]]
    elif a.group=='trained':trials=[(z,'trained',False) for z in plan['train'][6:18]]
    elif a.group=='held':trials=[(z,'held_out',False) for z in plan['test'][:12]]
    else:
        z=plan['train'][6];trials=[([z[0],None,None],'prev_only',False),([None,z[1],None],'cur_only',False),([z[0],z[1],None],'encoder_cut',True)]
    rows=[]
    for row,kind,cut in trials[a.start:a.stop]:
        r=probe(row,kind,cut);rows.append(r);atomic(a.out/'result.json',dict(scope=__doc__,margin=a.margin,gain=a.gain,veto=a.veto,relay=a.relay,contacts=len(w),group=a.group,rows=rows,physical=g.b.summary()));print(kind,r['pair'],r['top1'],r['target'],'unique',r['unique_top1'],'exact',r['exact'],'candidates',r['candidates'],flush=True)
    if a.save:np.savez_compressed(a.out/'contacts.npz',contacts=pp,weights=ww)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--src',type=Path,default=Path('distributed72a'));p.add_argument('--weights',type=Path,default=Path('contrast73a/weights.npz'));p.add_argument('--out',type=Path,required=True);p.add_argument('--margin',action='store_true');p.add_argument('--gain',type=float,default=4);p.add_argument('--veto',type=float,default=0);p.add_argument('--relay',type=float,default=.4);p.add_argument('--group',choices=['tune','trained','held','control'],default='tune');p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=6);p.add_argument('--steps',type=int,default=170);p.add_argument('--save',action='store_true');run(p.parse_args())
