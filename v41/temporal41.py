"""Experimental physical speech sequencing. Role-specific delay routes are
engineered, not learned grammar. Decode only shared lexical spike bursts."""
import ctypes as ct,json,random
import numpy as np

LABELS={'actor_word':['мальчик','девочка','учитель','учительница'],'verb_stem':['толкну','потяну'],'suffix':['+л','+ла'],'object_acc':['дверь','калитку','заслонку'],'object_nom':['дверь','калитка','заслонка'],'result_word':['открылась','закрылась']}
DEPTH={'actor_word':1,'verb_stem':2,'suffix':3,'object_acc':4,'object_nom':6,'result_word':7}

def burst(trace,words,gap=10,threshold=4):
    last=[-10000]*len(words);ev=[]
    for i,row in enumerate(trace):
        t=5*(i+1)
        for j,v in enumerate(row):
            if v>=threshold:
                if t-last[j]>gap:ev.append([t,words[j]])
                last[j]=t
    return ev

def experiment(g,banks,links,visual,scene,cases,seed,out):
    l=g.lib;used=set(sum(banks.values(),[]));free=iter(random.Random(seed+7701).sample(sorted(set(range(g.groups))-used),g.groups-len(used)))
    for name,args in [('fixed34',[ct.c_int]*3+[ct.c_float,ct.c_int,ct.c_int]),('relay29',[ct.c_int,ct.c_int,ct.c_float]),('mark_auto36',[ct.c_int,ct.c_float])]:
        f=getattr(l,name);f.argtypes=args;f.restype=ct.c_int
    words=sorted(set(sum(LABELS.values(),[])+['.']));wg={w:next(free) for w in words};edges=[];quiet=set(wg.values())
    def chain(src,dst,n):
        quiet.add(src);cur=src
        for j in range(n-1):
            u=next(free);quiet.add(u);edges.append((cur,u));cur=u
        edges.append((cur,dst));return cur
    for role in LABELS:
        for src,w in zip(banks[role],LABELS[role]):
            prev=chain(src,wg[w],DEPTH[role])
            if role in ('object_acc','result_word'):chain(prev,wg['.'],2)
    q=sorted(quiet);route=g.link(q,q,23)
    for s,d in edges:assert l.fixed34(route,s,d,3.,1,23)==0
    lexical=sorted(wg.values());other=sorted(quiet-set(lexical))
    slow=g.link(other,other,1)
    for k in other:
        assert l.relay29(k,slow,.4)==0
        assert l.fixed34(slow,k,k,36.,0,1)==0
    stop=g.link(lexical,lexical,1)
    for k in lexical:
        assert l.relay29(k,stop,.4)==0
        assert l.fixed34(stop,k,k,24.,0,1)==0
    assert l.mark_auto36(stop,.8)==0
    rows=[]
    from unified41 import SUB,SEX,ROOTS,ENDS,ACC,NOM,MECH,OUT
    for case in cases[:4]:
        p,a,o,fs=case;frame=scene(p,a,o,fs);g.reset();l.f27_enable(1);trace=[]
        for t in range(5,451,5):
            s=visual(frame,5) if t<=30 else g.advance(steps=5);trace.append(s[g.e[list(wg.values())]].sum(1).astype(int).tolist())
        ev=burst(trace,words);actual=[v for t,v in ev];gold=[SUB[p],ROOTS[a],'+'+ENDS[SEX[p]],ACC[o],'.',NOM[o],OUT[a^MECH[o]],'.'];rows.append(dict(case=case,expected=gold,actual=actual,events=ev,trace=trace,exact=actual==gold));print('temporal',seed,case[:3],actual==gold,actual,ev,flush=True)
        out.write_text(json.dumps(dict(scope=__doc__,seed=seed,words=words,word_groups=wg,rows=rows,structural_edges=len(edges),score=[sum(x['exact'] for x in rows),len(rows)],physical=g.b.summary()),ensure_ascii=False,indent=2)+'\n')
