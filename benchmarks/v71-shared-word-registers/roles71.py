"""V71 role-separated word registers, shared word output and replay on native V62.
Build rules depend on corpus trigrams, never on hand-written span transitions.
A context-specific coincidence gate replays its last input identity; all contexts
emitting a word converge on ONE shared word ensemble, with ONE output->input
feedback path for that word. EOS punctuation has no replay path. No host input,
reset, or link selection after two initial 3-ms word stimuli. Finite trained
contexts only: not general vocabulary coverage or held-out language competence.
"""
import argparse,json,shutil,random
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import expand69 as ex
import unify61 as u
import bench69 as b

EOS={'.','!','?'}
SEED=711664

def plan(e,m,n=2,depth=4):
    seqs=b.prefix(e,m['cursor']); counts=defaultdict(Counter)
    for s in seqs:
        for a,w,t in zip(s,s[1:],s[2:]):counts[a,w][t]+=1
    eligible={k:next(iter(v)) for k,v in counts.items() if len(v)==1 and all(w.isalpha() for w in k) and (next(iter(v)).isalpha() or next(iter(v)) in EOS) and len(set([*k,next(iter(v))]))==3}
    old={tuple(z[:2]):z[2] for z in m['context69_triples']}
    # Plan is fixed before any physical experiment. Choose two shared-target
    # families with different current words and different successors; one path
    # must reach punctuation. No target is supplied at test time.
    by=defaultdict(list)
    for (a,w),t in eligible.items():
        if t.isalpha() and (w,t) in eligible:by[t].append((a,w))
    def follow(p):
        s=list(p);seen=set()
        for _ in range(depth):
            k=tuple(s[-2:]);t=eligible.get(k)
            if t is None or k in seen:break
            seen.add(k);s.append(t)
            if t in EOS:break
        return s
    fam=[]
    for t,ps in sorted(by.items()):
        for i,p in enumerate(sorted(ps)):
            for q in sorted(ps)[i+1:]:
                if p[1]==q[1] or eligible[p[1],t]==eligible[q[1],t]:continue
                s,v=follow(p),follow(q)
                if min(len(s),len(v))<4 or not (s[-1] in EOS or v[-1] in EOS):continue
                zz=list(zip(s,s[1:],s[2:]))+list(zip(v,v[1:],v[2:]));
                if any(tuple(z[:2]) in old for z in zz):continue
                if len({z[:2] for z in zz})!=len(zz):continue
                fam.append((t,s,v))
    rng=random.Random(SEED);rng.shuffle(fam);used=set(old);selected=[];targets=set();new=[]
    for t,s,v in fam:
        zz=list(zip(s,s[1:],s[2:]))+list(zip(v,v[1:],v[2:]));ks={z[:2] for z in zz}
        if t in targets or used&ks:continue
        selected.append(dict(shared=t,paths=[s,v]));targets.add(t);used|=ks;new.extend(zz)
        if len(selected)==n:break
    assert len(selected)==n
    return dict(seed=SEED,cursor=m['cursor'],eligible_contexts=len(eligible),candidate_families=len(fam),families=selected,triples=[list(z) for z in new])

def build(a):
    x,m=ex.load(a.cp);e,d,p,active,inh,paths,*_=x;g=e.g;l=e.l
    design=plan(e,m,a.families,a.depth);u.tr.dump(a.out/'design.json',design);print('DESIGN',design,flush=True)
    triples=design['triples'];used=set(m['context69_groups']+m['context69_order_groups']+m['motor70_groups']);spare=iter(int(j) for j in ex.SPARE if j not in used)
    pp,ww=g.export();ctx=[];order=[];motor=[];cl=[];ol=[];ml=[];shared=[];feedback=[];quench=[];identity_links=[]
    def link(src,dst,delay,ls):
        k=g.link(list(map(int,src)),list(map(int,dst)),delay);p.links.append(k);ls.append(k);return k
    def fix(k,s,t,w,exc=1,delay=23):assert l.fixed34(k,int(s),int(t),w,exc,delay)==0
    prev_id={w:next(spare) for w in sorted({v for v,w,t in triples})}
    cur_id={w:next(spare) for w in sorted({w for v,w,t in triples}|{t for v,w,t in triples if t not in EOS})}
    for w,h in cur_id.items():
        if w in EOS:continue
        k=link([h],[e.pre[e.ix[w]]],1,identity_links);fix(k,h,e.pre[e.ix[w]],a.input_gain,1,1)
    for v,w,t in triples:
        h,q,o=next(spare),next(spare),next(spare);ctx.append(h);order.append(q);motor.append(o)
        pre,last,post=prev_id[v],cur_id[w],e.post[e.ix[t]]
        k=link([pre,last],[h],3,cl);fix(k,pre,h,a.afferent,1,23);fix(k,last,h,a.afferent,1,1)
        k=link([h],[post],3,cl);g.reset();l.f27_enable(0);g.advance([h],30);assert l.f30_capture_pre(k)==0;g.reset();g.advance([post],30);assert l.f30_observe_post(k,1.)==0;g.consolidate(k,12.,0.,2)
        k=link([last],[q],23,ol);fix(k,last,q,2.4,1,23);k=link([q],[h],1,ol);assert l.relay29(q,k,.8)==0;fix(k,q,h,12.,0,23)
        k=link([h,post],[o],1,ml);fix(k,h,o,.4,1,23);fix(k,post,o,a.lex,1,1)
    alltr=triples;allmot=motor
    # This table has one ensemble per word type, irrespective of contexts.
    words=sorted(set(z[2] for z in alltr));bus={w:next(spare) for w in words}
    for o,(_,w,t) in zip(allmot,alltr):
        k=link([o],[bus[t]],23,shared);fix(k,o,bus[t],a.gain,1,23)
        if t not in EOS and w in prev_id:
            k=link([o],[prev_id[w]],23,feedback);fix(k,o,prev_id[w],a.gain,1,23)
    # Only one replay edge for each output word, no next-context-specific edges.
    for t,h in bus.items():
        if t in EOS:continue
        k=link([h],[cur_id[t]],23,feedback);fix(k,h,cur_id[t],a.gain,1,23)
    k=link(allmot,allmot,1,quench)
    for o in allmot:
        assert l.relay29(o,k,.8)==0
        for _ in range(2):fix(k,o,o,36.,0,23)
    if a.bus_quench:
        k=link(list(bus.values()),list(bus.values()),1,quench)
        for o in bus.values():
            assert l.relay29(o,k,.8)==0
            for _ in range(2):fix(k,o,o,36.,0,23)
    if a.register_quench:
        groups=list(prev_id.values())+list(cur_id.values())
        k=link(groups,groups,1,quench)
        for o in groups:
            assert l.relay29(o,k,.8)==0
            for _ in range(2):fix(k,o,o,36.,0,23)
    p1,w1=g.export();key=lambda p,w:Counter(tuple(z)+(int(v),) for z,v in zip(p,w.view('uint32')));assert not key(pp,ww)-key(p1,w1)
    added=cl+ol+ml+shared+feedback+quench+identity_links;g.reset();p.mode(paths+active+inh+added)
    cp=a.out/'checkpoint';h=u.save_native(e,cp);shutil.copy2(a.cp/'steps.json',cp/'steps.json');h['steps.json']=u.tr.sha(cp/'steps.json');m.update(files=h,extra_cognitive_links=m['extra_cognitive_links']+added,context69_groups=m['context69_groups']+ctx,context69_triples=m['context69_triples']+alltr,context69_links=m['context69_links']+cl+ol,context69_order_groups=m['context69_order_groups']+order,context69_order_links=m['context69_order_links']+ol,motor70_groups=m['motor70_groups']+allmot,motor70_links=m['motor70_links']+ml,word71_prev=prev_id,word71_current=cur_id,word71_identity_links=identity_links,word71_context_links=cl+ol,word71_context_groups=ctx,word71_motor_links=ml,word71_motor_groups=motor,word71_triples=triples,word71_bus=bus,word71_output_links=shared,word71_feedback_links=feedback,word71_quench_links=quench,word71_plan=design,word71_params=[a.gain,a.bus_quench,a.input_gain,a.register_quench,a.afferent,a.lex],graph_contacts=len(w1),cognitive_contacts=m['cognitive_contacts']+len(w1)-len(ww),parent_manifest_sha256=u.tr.sha(a.cp/'manifest.json'));u.tr.dump(cp/'manifest.json',m)
    print('BUILD',len(alltr),'contexts',len(bus),'unique output words',len(w1)-len(ww),'contacts',flush=True)
    return x,m

def bursts(trace,labels,index,gap=20,threshold=4):
    out=[]
    for j,w in enumerate(labels):
        chunks=[]
        for row in trace:
            step,n=row[0],row[index][j]
            if not n:continue
            if not chunks or step-chunks[-1][-1][0]>gap:chunks.append([])
            chunks[-1].append((step,n))
        for c in chunks:
            if sum(v for _,v in c)<threshold:continue
            s=0
            for step,v in c:
                s+=v
                if s>=threshold:break
            out.append(dict(word=w,group=j,time_ms=step/10,spikes=sum(v for _,v in c)))
    return sorted(out,key=lambda z:(z['time_ms'],z['group']))

def trial(a,x,m):
    e,d,p,active,inh,paths,*_=x;g=e.g;l=e.l
    labels=list(m['word71_bus']);bus=np.array([m['word71_bus'][w] for w in labels]);mot=np.array(m['word71_motor_groups']);ctx=np.array(m['word71_context_groups']);ts=m['word71_triples'];rows=[]
    prompts=[s for f in m['word71_plan']['families'] for s in f['paths']]
    for i,s in enumerate(prompts):
        if not a.start<=i<a.stop:continue
        prompt=s[:2];expected=s[2:]
        if a.mode=='reverse':prompt=prompt[::-1];expected=[]
        if a.mode=='single':prompt=[None,prompt[1]];expected=[]
        if a.mode=='first':prompt=[prompt[0],None];expected=[]
        if a.mode=='mismatch':
            prompt=[prompt[0],prompts[(i+1)%len(prompts)][1]];expected=[]
            assert tuple(prompt) not in {tuple(z[:2]) for z in ts}
        if a.mode=='cut':expected=expected[:1]
        g.reset();p.mode(m['word71_identity_links']+m['word71_context_links']+m['word71_motor_links']+m['word71_output_links']+m['word71_quench_links']+([] if a.mode=='cut' else m['word71_feedback_links']));l.f27_enable(1)
        for k in e.links.values():l.f27_link_enable(k,1)
        trace=[]
        for step in range(5,a.steps+1,5):
            cue=prompt[0] if step<=30 else prompt[1] if step<=60 else None
            reg=m['word71_prev'] if step<=30 else m['word71_current'];z=g.advance([reg[cue]] if cue in reg else [],5)
            trace.append([step,z[g.e[bus]].sum(1).astype(int).tolist(),z[g.e[mot]].sum(1).astype(int).tolist(),z[g.e[ctx]].sum(1).astype(int).tolist(),z[g.e[list(m['word71_prev'].values())]].sum(1).astype(int).tolist(),z[g.e[list(m['word71_current'].values())]].sum(1).astype(int).tolist()])
        bb=bursts(trace,labels,1);mm=bursts(trace,[t for _,_,t in ts],2);got=[q['word'] for q in bb];times=[q['time_ms'] for q in bb]
        row=dict(i=i,mode=a.mode,prompt=prompt,expected=expected,got=got,exact=got==expected and len(set(times))==len(times),bus_bursts=bb,motor_bursts=mm,trace=trace,observed_ms=a.steps/10);rows.append(row);u.tr.dump(a.out/'result.json',dict(cursor=m['cursor'],rows=rows,params=m['word71_params']));print('CASE',i,a.mode,prompt,'GOT',got,'EXPECTED',expected,'EXACT',row['exact'],'TIMES',times,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--restore',action='store_true');p.add_argument('--build-only',action='store_true');p.add_argument('--families',type=int,default=2);p.add_argument('--depth',type=int,default=4);p.add_argument('--gain',type=float,default=3.);p.add_argument('--input-gain',type=float,default=3.);p.add_argument('--afferent',type=float,default=.55);p.add_argument('--lex',type=float,default=.15);p.add_argument('--bus-quench',action='store_true');p.add_argument('--register-quench',action='store_true');p.add_argument('--mode',choices=['normal','cut','reverse','single','first','mismatch'],default='normal');p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=4);p.add_argument('--steps',type=int,default=1000);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);x,m=ex.load(a.cp) if a.restore else build(a)
    if not a.build_only:trial(a,x,m)
