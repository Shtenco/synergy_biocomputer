"""Uniform native context competition for role-separated registers.
For every pair of trained contexts sharing one role, the present identity in
that role's counterpart inhibits incompatible candidates. No phrase-specific
exception or host action. Preserves all old contacts and native state files.
"""
import argparse,json,shutil
from pathlib import Path
from collections import Counter,defaultdict
import expand69 as ex
import unify61 as u

def main(a):
    a.out.mkdir(parents=True,exist_ok=False);x,m=ex.load(a.cp);e,d,p,active,inh,paths,*_=x;g=e.g;l=e.l;pp,ww=g.export()
    ts=m['word71_triples'];hs=m['word71_context_groups'];pairs=set()
    for i,(v,w,t) in enumerate(ts):
        for j,(v2,w2,t2) in enumerate(ts):
            if i==j:continue
            if v==v2 and w!=w2:pairs.add((m['word71_current'][w],hs[j]))
            if a.both and w==w2 and v!=v2:pairs.add((m['word71_prev'][v],hs[j]))
    k=g.link(sorted({s for s,t in pairs}),sorted({t for s,t in pairs}),1);p.links.append(k)
    for s in sorted({s for s,t in pairs}):assert l.relay29(s,k,a.relay)==0
    for s,t in sorted(pairs):
        for _ in range(a.repeats):assert l.fixed34(k,s,t,a.gain,0,1)==0
    p1,w1=g.export();key=lambda p,w:Counter(tuple(z)+(int(v),) for z,v in zip(p,w.view('uint32')));assert not key(pp,ww)-key(p1,w1)
    g.reset();p.mode(paths+active+inh+[k]);cp=a.out/'checkpoint';h=u.save_native(e,cp);shutil.copy2(a.cp/'steps.json',cp/'steps.json');h['steps.json']=u.tr.sha(cp/'steps.json');assert all(h[n]==m['files'][n] for n in ['base.bin','chem.bin','bank.bin','steps.json']);m.update(files=h,extra_cognitive_links=m['extra_cognitive_links']+[k],word71_quench_links=m['word71_quench_links']+[k],word71_competition_link=k,word71_competition_params=[a.gain,a.relay,a.repeats,a.both],word71_competition_pairs=sorted(pairs),graph_contacts=len(w1),cognitive_contacts=m['cognitive_contacts']+len(w1)-len(ww),parent_manifest_sha256=u.tr.sha(a.cp/'manifest.json'));u.tr.dump(cp/'manifest.json',m);print('COMPETITION',len(pairs),'pairs',len(w1)-len(ww),'new contacts',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gain',type=float,default=36.);p.add_argument('--relay',type=float,default=.4);p.add_argument('--repeats',type=int,default=1);p.add_argument('--both',action='store_true');main(p.parse_args())
