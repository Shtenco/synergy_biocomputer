"""Biophysical episodic narration pilot. Distinct event assemblies, shared lexical assemblies.
Training receives adjacent events and event-to-word labels; no full sequence is supplied at inference.
A generic burst segmenter can emit the same word more than once. This is not autonomous grammar.
"""
import argparse, ctypes as ct, json, os, random, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'engine'));os.environ['BIO_ENGINE']=str(ROOT/'engine/deep_v38.so')
from graph27 import Graph
STORIES=[['мальчик','взял','ключ','.','потом','мальчик','открыл','дверь','.'],['девочка','нашла','книгу','.','потом','девочка','прочитала','книгу','.']]
def decode(trace,words,gap=10,threshold=4,bin_steps=5):
    last=[-100000]*len(words);out=[]
    for i,row in enumerate(trace):
        t=(i+1)*bin_steps
        for j,v in enumerate(row):
            if v>=threshold:
                if t-last[j]>gap:out.append((t,words[j]))
                last[j]=t
    return out

def run(seed,output,delay=23,gap=10,steps=400,quiet=300,full=False,inhibit=0,tau=5):
    start=time.monotonic();r=random.Random(seed);g=Graph(500,10000,seed,1);l=g.lib
    for name,args in [('configure36',[ct.c_int,ct.c_float]),('configure_chem37',[ct.c_int]),('f30_capture_pre',[ct.c_int]),('f30_observe_post',[ct.c_int,ct.c_float])]:
        f=getattr(l,name);f.argtypes=args;f.restype=None if name=='configure36' else ct.c_int
    l.configure36(2,0);assert l.configure_chem37(1)==0
    words=sorted(set(sum(STORIES,[])));groups=r.sample(range(g.groups),sum(map(len,STORIES))+len(words));nodes=[groups[:len(STORIES[0])],groups[len(STORIES[0]):sum(map(len,STORIES))]];wg=groups[sum(map(len,STORIES)):];word_group=dict(zip(words,wg));mapping={n:word_group[w] for ns,ss in zip(nodes,STORIES) for n,w in zip(ns,ss)};edges=[(u,v) for ns in nodes for u,v in zip(ns,ns[1:])];allnodes=sum(nodes,[])
    rel=g.link(allnodes,allnodes,delay);lex=g.link(allnodes,wg,3)
    observations=[(rel,u,v) for u,v in edges]+[(lex,u,v) for u,v in mapping.items()];r.shuffle(observations)
    for link,u,v in observations:
        g.reset();l.f27_enable(0);g.advance([u],30);assert l.f30_capture_pre(link)==0
        g.reset();g.advance([v],30);assert l.f30_observe_post(link,1.)==0
    for link in [rel,lex]:g.consolidate(link,3.,0.,1)
    p,w=g.export();index={int(c):k for k in groups for c in g.e[k]}
    for link,expected in [(rel,edges),(lex,list(mapping.items()))]:
        actual={(index[int(x[1])],index[int(x[0])]) for x in p if x[2]==link and x[4]==1};assert actual==set(expected),(link,actual,expected)
    if inhibit:
        for name,args in [('relay29',[ct.c_int,ct.c_int,ct.c_float]),('fixed34',[ct.c_int]*3+[ct.c_float,ct.c_int,ct.c_int]),('mark_auto36',[ct.c_int,ct.c_float])]:
            f=getattr(l,name);f.argtypes=args;f.restype=ct.c_int
        q=g.link(groups,groups,1)
        for k in groups:
            assert l.relay29(k,q,.4)==0
            assert l.fixed34(q,k,k,inhibit,0,1)==0
        assert l.mark_auto36(q,tau)==0
    rows=[]
    def save():
        result=dict(scope=__doc__,seed=seed,cells=10000,delay_steps=delay,decoder_gap_steps=gap,quiet_steps=quiet,probe_steps=steps,words=words,nodes=nodes,word_groups=wg,training_episodes=len(observations),contacts=len(w),inhibition_gain=inhibit,inhibition_tau_ms=tau,edges=edges,mapping=mapping,rows=rows,physical=g.b.summary(),wall_s=time.monotonic()-start)
        result['scores']={m:[sum(x['exact'] for x in rows if x['mode']==m),sum(x['mode']==m for x in rows)] for m in sorted({x['mode'] for x in rows})};output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    def probe(story,offset,mode,reset=True):
        if reset:g.reset()
        l.f27_enable(1);l.f27_link_enable(rel,int(mode!='relation_cut'));l.f27_link_enable(lex,int(mode!='lexical_cut'))
        trace=[];c=nodes[story][offset]
        for t in range(5,steps+1,5):
            s=g.advance([c] if t<=30 else [],5);trace.append(s[g.e[wg]].sum(1).astype(int).tolist())
        events=decode(trace,words,gap);actual=[x[1] for x in events];gold=STORIES[story][offset:];row=dict(story=story,offset=offset,mode=mode,reset=reset,expected=gold,actual=actual,events=events,trace=trace,exact=actual==gold);rows.append(row);print(seed,mode,story,offset,row['exact'],' '.join(actual),events,flush=True);save()
    for i in [0,1]:probe(i,0,'isolated')
    if full:
        for i in [0,1]:probe(i,4,'suffix')
        for mode in ['relation_cut','lexical_cut','restored']:probe(0,0,mode)
    for j,i in enumerate([0,1,0,1] if full else [0,1]):
        if j:g.advance(steps=quiet)
        probe(i,0,'continuous',reset=(j==0))
    save()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--delay',type=int,default=23);ap.add_argument('--gap',type=int,default=10);ap.add_argument('--steps',type=int,default=400);ap.add_argument('--quiet',type=int,default=300);ap.add_argument('--full',action='store_true');ap.add_argument('--inhibit',type=float,default=0);ap.add_argument('--tau',type=float,default=5);a=ap.parse_args();run(a.seed,a.output,a.delay,a.gap,a.steps,a.quiet,a.full,a.inhibit,a.tau)
