"""Explicit engineering scaffolds for one-shot associative memory and adaptive planning.
Not a claim of emergent planning or biophysical implementation.
"""
from collections import Counter,defaultdict,deque
from itertools import combinations
import json,random,statistics
from pathlib import Path

class Episode:
    def __init__(self):self.single=defaultdict(Counter);self.pair=defaultdict(Counter);self.records={}
    def observe(self,key,value):
        key=tuple(sorted(key));old=self.records.get(key)
        for bank,features in ((self.single,[(x,) for x in key]),(self.pair,combinations(key,2))):
            for f in features:
                if old is not None:bank[f][old]-=1
                bank[f][value]+=1
        self.records[key]=value
    def retrieve(self,cue,mode):
        key=tuple(sorted(cue));scores=Counter()
        if mode=='exact':return self.records.get(key,-1)
        if mode=='nearest':
            return max(self.records.items(),key=lambda x:(len(set(x[0])&set(cue)),x[0]))[1]
        if mode=='recent':return list(self.records.values())[-1]
        for f in ([(x,) for x in key] if mode=='single' else combinations(key,2)):
            scores.update((self.single if mode=='single' else self.pair).get(f,{}))
        return max(scores,key=lambda j:(scores[j],-j)) if scores else -1

def memory(seed,capacity,noise):
    r=random.Random(seed);modes=('pair','single','nearest','exact','recent');good=Counter();n=0
    for _ in range(100):
        e=Episode();keys=[]
        while len(keys)<capacity:
            key=tuple(sorted(r.sample(range(64),8)))
            if key not in e.records:e.observe(key,r.randrange(16));keys.append(key)
        # Four fact overwrites, exercising local depression of obsolete associations.
        for key in r.sample(keys,4):e.observe(key,(e.records[key]+1+r.randrange(15))%16)
        for key in r.sample(keys,8):
            y=e.records[key];cue=r.sample(list(key),8-noise)+r.sample(list(set(range(64))-set(key)),noise)
            for mode in modes:good[mode]+=int(e.retrieve(cue,mode)==y)
            n+=1
    return dict(seed=seed,capacity=capacity,noise=noise,targets=n,correct=dict(good),accuracy={m:good[m]/n for m in modes})

MOVES=((-1,0),(1,0),(0,-1),(0,1))
def graph(seed):
    r=random.Random(seed);nodes=[(i,j) for i in range(8) for j in range(8)];edges=[]
    for a in nodes:
        for d in MOVES:
            b=(a[0]+d[0],a[1]+d[1])
            if b in nodes and a<b:edges.append((a,b))
    r.shuffle(edges);adj={a:set() for a in nodes};unseen=set(nodes);unseen.remove(nodes[0]);front={nodes[0]}
    # Connected spanning graph plus extra edges. Layout not known to planner.
    while unseen:
        a,b=next((a,b) for a,b in edges if (a in front)!=(b in front));adj[a].add(b);adj[b].add(a);front.update((a,b));unseen.discard(a);unseen.discard(b)
    for a,b in edges:
        if r.random()<.35:adj[a].add(b);adj[b].add(a)
    return adj

def path(adj,start,goal):
    q=deque([start]);prev={start:None}
    while q:
        u=q.popleft()
        if u==goal:
            out=[]
            while prev[u] is not None:out.append(u);u=prev[u]
            return out[::-1]
        for v in sorted(adj.get(u,())):
            if v not in prev:prev[v]=u;q.append(v)
    return None

def plan(seed):
    r=random.Random(seed);world=graph(seed);nodes=sorted(world);learned={u:set() for u in nodes};u=r.choice(nodes)
    # Learn by interactions, not access to the full world graph.
    for _ in range(1800):
        dx,dy=r.choice(MOVES);v=(u[0]+dx,u[1]+dy)
        if v in world[u]:learned[u].add(v);learned[v].add(u);u=v
    seen=sum(map(len,learned.values()))//2;true_edges=sum(map(len,world.values()))//2
    queries=[]
    while len(queries)<100:
        a,b=r.sample(nodes,2)
        if (a,b) not in queries and len(path(world,a,b))>=6:queries.append((a,b))
    changed={u:set(v) for u,v in world.items()};edges=[(a,b) for a in nodes for b in sorted(changed[a]) if a<b];r.shuffle(edges);removed=0
    for a,b in edges:
        changed[a].remove(b);changed[b].remove(a)
        if path(changed,a,b) is None:changed[a].add(b);changed[b].add(a)
        else:removed+=1
        if removed>=max(1,true_edges//6):break
    rows={}
    for scenario,env in [('original',world),('intervention',changed)]:
        rows[scenario]={}
        for mode in ('adaptive','frozen','random','oracle'):
            good=steps=failures=0;regret=[];rng=random.Random(seed+123)
            for start,goal in queries:
                local={u:set(v) for u,v in learned.items()};u=start;dist=len(path(env,start,goal));actions=0
                for t in range(80):
                    if u==goal:break
                    if mode=='random':v=rng.choice(sorted(env[u]))
                    else:
                        p=path(env if mode=='oracle' else local,u,goal)
                        if not p:break
                        v=p[0]
                    actions+=1
                    if v in env[u]:u=v
                    else:
                        failures+=1
                        if mode=='adaptive':local[u].discard(v);local[v].discard(u)
                        else:break
                if u==goal:good+=1;steps+=actions;regret.append(actions-dist)
            rows[scenario][mode]=dict(correct=good,targets=len(queries),mean_steps=steps/good if good else None,mean_regret=statistics.mean(regret) if regret else None,failed_actions=failures)
    return dict(seed=seed,learned_edges=seen,true_edges=true_edges,removed_edges=removed,results=rows)

if __name__=='__main__':
    out=dict(memory=[memory(s,c,n) for s in (42,43,44) for c in (8,32,64) for n in (0,2,4)],planning=[plan(s) for s in (42,43,44)])
    Path('memory_plan_results.json').write_text(json.dumps(out,indent=2));print('completed',len(out['memory']),len(out['planning']))
