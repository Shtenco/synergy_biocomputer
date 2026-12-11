"""V72 standalone distributed electrochemical associative-memory pilot.
Same full 60,700-cell C++ solver as V71; fresh state, NOT a replacement or
migration of V71. Two sparse role codes drive a shared mixed-selectivity bank
of D*D ensembles. No per-pair population. Native pre/post spike eligibility
trains one shared readout link. New pair tests do not teach targets. No claim
of autonomous text, grammar, or semantic generalization.
"""
import argparse,ctypes as ct,hashlib,json,os,random,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import migrate62 as m
import unify61 as u
SEED=7201991

def atomic(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sequences(p):
    out=defaultdict(list)
    for z in json.loads(p.read_text()):
        s=out[z['document']]
        if not s:s.append(z['source'])
        assert s[-1]==z['source'];s.append(z['target'])
    return list(out.values())
def plan(p,n,hold):
    rows=defaultdict(set)
    for s in sequences(p):
        for v,w,t in zip(s,s[1:],s[2:]):
            if all(x.isalpha() for x in (v,w,t)):rows[v,w].add(t)
    by=defaultdict(list)
    for (v,w),ts in sorted(rows.items()):
        if len(ts)==1:by[next(iter(ts))].append([v,w,next(iter(ts))])
    by={t:xs for t,xs in by.items() if len(xs)>=2};rng=random.Random(SEED);train=[];test=[]
    for t,xs in sorted(by.items()):
        rng.shuffle(xs);train.append(xs[0]);test.extend(xs[1:])
    rng.shuffle(test);reserve=test[:hold];train.extend(test[hold:]);rng.shuffle(train)
    # Retain at least one exposure of each test target in the fitted set.
    keep={}
    for x in train:keep.setdefault(x[2],x)
    chosen=list(keep.values());seen={tuple(x) for x in chosen}
    chosen.extend(x for x in train if tuple(x) not in seen and len(chosen)<n)
    assert len(chosen)==n and all(x[2] in {q[2] for q in chosen} for x in reserve)
    rng.shuffle(chosen)
    return dict(seed=SEED,pool=sum(len(x) for x in by.values()),train=chosen,test=reserve,labels=sorted({x[2] for x in chosen}),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def code(w,role,d,k):
    # Shared sparse role basis: code for a word never depends on partner/target.
    return sorted(range(d),key=lambda j:hashlib.sha256(f'{SEED}:{role}:{w}:{j}'.encode()).digest())[:k]
def main(a):
    a.out.mkdir(parents=True,exist_ok=False);design=plan(a.log,a.train,a.hold);atomic(a.out/'plan.json',design)
    D=a.dim;K=a.active;labels=design['labels'];rng=random.Random(SEED+1)
    slots=rng.sample(range(a.cells//20),2*D+D*D+len(labels));prev=np.array(slots[:D]);cur=np.array(slots[D:2*D]);mix=np.array(slots[2*D:2*D+D*D]).reshape(D,D);out=np.array(slots[2*D+D*D:]);labelid={w:j for j,w in enumerate(labels)}
    os.environ['BIO_ENGINE']=str(m.ENG);g=m.Graph(a.cells//20,a.cells,u.SEED,4);l=g.lib
    for name,args,ret in [('configure36',[ct.c_int,ct.c_float],None),('configure_chem37',[ct.c_int],ct.c_int),('init31',[ct.c_float],ct.c_int),('enable31',[ct.c_int],None),('fixed34',[ct.c_int,ct.c_int,ct.c_int,ct.c_float,ct.c_int,ct.c_int],ct.c_int),('relay29',[ct.c_int,ct.c_int,ct.c_float],ct.c_int),('f30_capture_pre',[ct.c_int],ct.c_int),('f30_observe_post',[ct.c_int,ct.c_float],ct.c_int)]:
        f=getattr(l,name);f.argtypes=args;f.restype=ret
    l.configure36(2,0);assert l.configure_chem37(1)==0;l.configure(1,1);assert l.init31(.001)==0;l.enable31(1)
    enc=g.link(np.r_[prev,cur],mix.ravel(),3);rd=g.link(mix.ravel(),out,3)
    for i in range(D):
        for j in range(D):
            assert l.fixed34(enc,int(prev[i]),int(mix[i,j]),a.afferent,1,23)==0
            assert l.fixed34(enc,int(cur[j]),int(mix[i,j]),a.afferent,1,1)==0
    def pulse(v,w):
        g.reset();l.f27_enable(1);l.f27_link_enable(enc,1)
        g.advance(prev[code(v,'prev',D,K)] if v is not None else [],30)
        g.advance(cur[code(w,'cur',D,K)] if w is not None else [],30)
        sp=g.advance([],50)
        return sp[g.e[mix.ravel()]].sum(1).astype(int)
    def expect(v,w):return sorted(i*D+j for i in code(v,'prev',D,K) for j in code(w,'cur',D,K)) if v is not None and w is not None else []
    def teach(row):
        v,w,t=row;l.f27_link_enable(rd,0);c=pulse(v,w);hit=np.flatnonzero(c>=4).tolist();assert l.f30_capture_pre(rd)==0
        g.reset();sp=g.advance([out[labelid[t]]],30);assert l.f30_observe_post(rd,1.)==0
        return dict(pair=[v,w],target=t,feature_hits=hit,feature_counts=c.tolist(),expected_features=expect(v,w),exact_features=hit==expect(v,w),teacher_spikes=int(sp[g.e[out[labelid[t]]]].sum()))
    hist=[];t0=time.monotonic()
    for i,row in enumerate(design['train']):
        hist.append(teach(row))
        if i%8==7 or i+1==len(design['train']):
            atomic(a.out/'train.json',dict(rows=hist,elapsed_s=time.monotonic()-t0,physical=g.b.summary()));print('TEACH',i+1,'/',len(design['train']),'features exact',sum(z['exact_features'] for z in hist),'teachers',sum(z['teacher_spikes']>0 for z in hist),flush=True)
    # Freeze measured native statistics, then choose gains only on six training probes.
    def consolidate(gain,inh,mode):
        g.consolidate(rd,gain,inh,mode)
        if mode==0:
            for h in mix.ravel():assert l.relay29(int(h),rd,.4)==0
        l.f27_link_enable(rd,1)
    def probe(row,kind,cut=False):
        v,w,t=row;g.reset();l.f27_enable(1);l.f27_link_enable(enc,int(not cut));l.f27_link_enable(rd,1)
        trace=[];fc=np.zeros(D*D,int);wc=np.zeros(len(out),int)
        for phase,groups,steps in [(0,prev[code(v,'prev',D,K)] if v is not None else [],30),(1,cur[code(w,'cur',D,K)] if w is not None else [],30),(2,[],50),(3,[],60)]:
            sp=g.advance(groups,steps);cc=sp[g.e[mix.ravel()]].sum(1).astype(int);oo=sp[g.e[out]].sum(1).astype(int);fc+=cc;wc+=oo;trace.append([phase,cc.tolist(),oo.tolist()])
        hit=np.flatnonzero(wc>=4);rank=sorted(hit.tolist(),key=lambda j:(-wc[j],labels[j]));return dict(kind=kind,pair=[v,w],target=t,features=np.flatnonzero(fc>=4).tolist(),expected_features=expect(v,w) if not cut else [],counts={labels[j]:int(wc[j]) for j in rank},top1=labels[rank[0]] if rank else None,exact=([labels[j] for j in rank]==[t]) if t else not rank,trace=trace)
    tuning=[]
    for gain,inh,mode in [(2.,0.,2),(6.,0.,2),(2.,4.,0),(4.,8.,0)]:
        consolidate(gain,inh,mode);rs=[probe(row,'tune') for row in design['train'][:6]];q=dict(params=[gain,inh,mode],rows=rs,top1=sum(z['top1']==z['target'] for z in rs),exact=sum(z['exact'] for z in rs));tuning.append(q);atomic(a.out/'tune.json',tuning);print('TUNE',q['params'],q['top1'],q['exact'],flush=True)
    best=max(tuning,key=lambda z:(z['exact'],z['top1'],-sum(len(r['counts']) for r in z['rows'])));consolidate(*best['params']);pp,ww=g.export();np.savez_compressed(a.out/'contacts.npz',contacts=pp,weights=ww)
    rows=[];picks=design['train'][6:6+a.probes];test=design['test'][:a.probes]
    trials=[(x,'trained',False) for x in picks]+[(x,'held_out',False) for x in test]+[([x[0],None,None],'prev_only',False) for x in picks[:4]]+[([None,x[1],None],'cur_only',False) for x in picks[:4]]+[([x[0],x[1],None],'encoder_cut',True) for x in picks[:4]]
    for row,kind,cut in trials:
        q=probe(row,kind,cut);rows.append(q);atomic(a.out/'result.json',dict(scope=__doc__,params=best['params'],roles=2*D,mixed=D*D,active_per_role=K,labels=labels,train_count=len(hist),learned_contacts=len(ww),training_exact_features=sum(z['exact_features'] for z in hist),rows=rows,physical=g.b.summary(),elapsed_s=time.monotonic()-t0));print('PROBE',kind,q['pair'],q['top1'],q['target'],q['exact'],'candidates',len(q['counts']),flush=True)
    # Save topology plus weights and native state; original main checkpoint untouched.
    meta=dict(engine_sha256=u.tr.sha(m.ENG),source_sha256=u.tr.sha(m.SRC),groups=dict(previous=prev.tolist(),current=cur.tolist(),mixed=mix.tolist(),output=out.tolist()),params=best['params'],labels=labels,links=[enc,rd]);atomic(a.out/'layout.json',meta)
    print('DONE',len(rows),'native contacts',len(ww),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--log',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--train',type=int,default=200);p.add_argument('--hold',type=int,default=40);p.add_argument('--dim',type=int,default=10);p.add_argument('--active',type=int,default=3);p.add_argument('--cells',type=int,default=60700);p.add_argument('--afferent',type=float,default=.45);p.add_argument('--probes',type=int,default=12);main(p.parse_args())
