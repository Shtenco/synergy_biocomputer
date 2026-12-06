"""Single V38 physical graph: image receptive fields, associative/episodic memory,
learned factorized morphology, causal conjunction, two-clause output. Spatial
panels, grammatical roles and transcription are engineered. Not autonomous
vision, syntax, open-ended language, far-domain generalization or AGI."""
import argparse,ctypes as ct,itertools,json,os,random,time,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
os.environ['BIO_ENGINE']=str(ROOT/'engine/deep_v38.so');sys.path.insert(0,str(ROOT/'engine'))
from graph27 import Graph
SUB=['мальчик','девочка','учитель','учительница']; SEX=[0,1,0,1]
ROOTS=['толкну','потяну']; ENDS=['л','ла']; ACC=['дверь','калитку','заслонку']; NOM=['дверь','калитка','заслонка']; MECH=[0,1,0]; OUT=['открылась','закрылась']

def scene(p,a,o,seed):
    rng=np.random.default_rng(seed);x=rng.uniform(0,.06,(2,16,32)).astype(np.float32)
    def square(t,y,z):
        dy,dz=rng.integers(-1,2,2);y+=dy;z+=dz;x[t,y-1:y+2,z-1:z+2]=rng.uniform(.8,1.)
    for t in range(2):
        if p is not None:square(t,4+8*(p//2),3+5*(p%2))
        if o is not None:square(t,3+5*o,15)
        if a is not None:square(t,8,25 if t==0 else (29 if a==0 else 21))
    return x

def retina(x):
    q=[x[:,0:8,0:5],x[:,0:8,5:11],x[:,8:16,0:5],x[:,8:16,5:11],x[:,0:6,12:19],x[:,6:11,12:19],x[:,11:16,12:19]]
    delta=np.maximum(x[1]-x[0],0);q += [delta[:,27:32],delta[:,19:24]]
    return np.clip((np.array([v.sum()/(2 if i<7 else 1) for i,v in enumerate(q)])-3)*8,0,30).astype(np.float32)

def run(seed,out,gain=.45,inhib=8.,full=False,rest=160,memory_window=60,quiet=1500,temporal=False,checkpoint=False):
    rng=random.Random(seed);start=time.monotonic();cells=10000;g=Graph(500,cells,seed,2);l=g.lib
    for name,args,rt in [('configure36',[ct.c_int,ct.c_float],None),('configure_chem37',[ct.c_int],ct.c_int),('f30_capture_pre',[ct.c_int],ct.c_int),('f30_observe_post',[ct.c_int,ct.c_float],ct.c_int),('relay29',[ct.c_int,ct.c_int,ct.c_float],ct.c_int)]:
        f=getattr(l,name);f.argtypes=args;f.restype=rt
    l.configure36(2,0);assert l.configure_chem37(1)==0
    ids=iter(rng.sample(range(g.groups),80));banks={};links={}
    def bank(name,n):
        b=[next(ids) for _ in range(n)];banks[name]=b;return b
    rp=bank('retina_person',4);ro=bank('retina_object',3);ra=bank('retina_motion',2);hp=bank('hip_person',4);ho=bank('hip_object',3);ha=bank('hip_action',2)
    person=bank('person',4);obj=bank('object',3);action=bank('action',2);actor=bank('actor_word',4);gender=bank('gender',2);suffix=bank('suffix',2);acc=bank('object_acc',3);nom=bank('object_nom',3);mech=bank('mechanism',2);verb=bank('verb_stem',2);binding=bank('cause_binding',4);result=bank('result_word',2);ep=bank('episode_cue',4)
    for name,s,d in [('p_sens',rp,hp),('o_sens',ro,ho),('a_sens',ra,ha),('p_mem',hp,person),('o_mem',ho,obj),('a_mem',ha,action),('actor',person,actor),('gender',person,gender),('suffix',gender,suffix),('acc',obj,acc),('nom',obj,nom),('mech',obj,mech),('verb',action,verb),('cause_word',binding,result),('cause',action+mech,binding),('episode',ep,hp+ho+ha)]:links[name]=g.link(s,d,3)
    def visual(frame,steps):
        x=np.zeros(cells,np.float32)
        for b,a in zip(rp+ro+ra,retina(frame)):x[g.e[b]]=a;x[g.i[b]]=a
        return g.b.advance(x[:cells//2],x[cells//2:],steps=steps)
    train=[]
    for nm,n,b,idx in [('p',4,hp,0),('o',3,ho,2),('a',2,ha,1)]:
        for j in range(n):
            values=[None]*3;values[idx]=j;frame=scene(*values,rng.randrange(1<<30));k=links[nm+'_sens']
            g.reset();l.f27_enable(0);visual(frame,30);assert l.f30_capture_pre(k)==0
            g.reset();g.advance([b[j]],30);assert l.f30_observe_post(k,1.)==0
            train.append(dict(kind='sensory',factor=nm,value=j,drive=retina(frame).tolist()))
    for nm in ['p_sens','o_sens','a_sens']:g.consolidate(links[nm],3.,0.,1)
    def teach(groups,names):
        g.teach(groups,[links[n] for n in names]);train.append(dict(kind='fact',groups=groups,links=names))
    for i in range(4):teach([hp[i],person[i],actor[i],gender[SEX[i]]],['p_mem','actor','gender'])
    for i in range(3):teach([ho[i],obj[i],acc[i],nom[i],mech[MECH[i]]],['o_mem','acc','nom','mech'])
    for i in range(2):teach([ha[i],action[i],verb[i]],['a_mem','verb'])
    for i in range(2):teach([gender[i],suffix[i]],['suffix'])
    for a,m in itertools.product(range(2),repeat=2):teach([action[a],mech[m],binding[a*2+m],result[a^m]],['cause','cause_word'])
    for name,k in links.items():
        if name not in ['p_sens','o_sens','a_sens','episode','cause']:g.consolidate(k,3.,0.,1)
    g.consolidate(links['cause'],gain,inhib,0)
    for k in action+mech:assert l.relay29(k,links['cause'],.4)==0
    rows=[]
    def save():
        scores={m:[sum(x['exact'] for x in rows if x['mode']==m),sum(x['mode']==m for x in rows)] for m in sorted({x['mode'] for x in rows})}
        out.write_text(json.dumps(dict(scope=__doc__,seed=seed,cells=cells,gain=gain,inhib=inhib,rest=rest,memory_window=memory_window,quiet=quiet,banks=banks,links=links,training=train,contacts=len(g.export()[1]),rows=rows,scores=scores,physical=g.b.summary(),wall_s=time.monotonic()-start),ensure_ascii=False,indent=2)+'\n')
    def read(c,b,labels):
        vals=[v for z,v in zip(b,labels) if c[z]>=4];return vals[0] if len(vals)==1 else None
    def probe(case,mode='visual',cut=(),reset=True,memory=None):
        p,a,o,fs=case;frame=scene(p,a,o,fs)
        if reset:g.reset()
        l.f27_enable(1)
        for k in links:l.f27_link_enable(links[k],int(k not in cut))
        s=(visual(frame,30) if memory is None else g.advance([ep[memory]],30))+g.advance(steps=rest);c=s[g.e].sum(1).astype(int)
        parts=[read(c,b,lab) for b,lab in [(actor,SUB),(verb,ROOTS),(suffix,ENDS),(acc,ACC),(nom,NOM),(result,OUT)]]
        expected=f'{SUB[p].capitalize()} {ROOTS[a]}{ENDS[SEX[p]]} {ACC[o]}. {NOM[o].capitalize()} {OUT[a^MECH[o]]}.'
        actual=f'{parts[0].capitalize()} {parts[1]}{parts[2]} {parts[3]}. {parts[4].capitalize()} {parts[5]}.' if None not in parts else None
        row=dict(case=case,mode=mode,cut=list(cut),reset=reset,memory=memory,drive=retina(frame).tolist(),expected=expected,actual=actual,parts=parts,exact=actual==expected,spikes={name:c[b].tolist() for name,b in banks.items()});rows.append(row);print(seed,mode,case[:3],row['exact'],parts,'bind',row['spikes']['cause_binding'],flush=True);save()
    cases=[(p,a,o,rng.randrange(1<<30)) for p,a,o in itertools.product(range(4),range(2),range(3))];rng.shuffle(cases)
    for case in cases if full else cases[:4]:probe(case)
    if temporal:
        from temporal41 import experiment
        experiment(g,banks,links,visual,scene,cases,seed,out.with_name(out.stem+'_temporal.json'))
    if full:
        for mode,cut in [('sensory_cut',('p_sens',)),('memory_cut',('p_mem',)),('grammar_cut',('gender',)),('causal_cut',('cause',)),('restored',())]:probe(cases[0],mode,cut)
        for j,case in enumerate(cases[:4]):
            p,a,o,fs=case;frame=scene(p,a,o,fs);g.reset();l.f27_enable(0);g.advance([ep[j]],30);assert l.f30_capture_pre(links['episode'])==0
            g.reset();l.f27_enable(1);visual(frame,memory_window);assert l.f30_observe_post(links['episode'],1.)==0;train.append(dict(kind='one_shot_visual_episode',cue=j,case=case))
        g.consolidate(links['episode'],3.,0.,1)
        for j,case in enumerate(cases[:4]):probe(case,'episodic',memory=j)
        probe(cases[0],'episode_cut',('episode',),memory=0);probe(cases[0],'episode_restored',memory=0)
        for j,case in enumerate(cases[4:8]):
            if j:g.advance(steps=quiet)
            probe(case,'continuous',reset=j==0)
        p,w=g.export();np.savez_compressed(out.with_suffix('.npz'),contacts=p,weights=w)
        if checkpoint:
            from checkpoint41 import checkpoint as replay_checkpoint
            replay_checkpoint(g,visual,scene,cases[8],out.with_name(out.stem+'_checkpoint'))
    save()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--gain',type=float,default=.45);p.add_argument('--inhib',type=float,default=8.);p.add_argument('--full',action='store_true');p.add_argument('--rest',type=int,default=160);p.add_argument('--memory-window',type=int,default=60);p.add_argument('--quiet',type=int,default=1500);p.add_argument('--temporal',action='store_true');p.add_argument('--checkpoint',action='store_true');a=p.parse_args();assert not (a.full and a.temporal);assert not a.checkpoint or a.full;run(a.seed,a.output,a.gain,a.inhib,a.full,a.rest,a.memory_window,a.quiet,a.temporal,a.checkpoint)
