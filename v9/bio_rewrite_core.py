"""BIO100 v0.2: extended, reduced conductance-based cortical microcircuit.
Units: mV, ms, pF, nS, pA, mM (Ca: micromolar), fL. Field ligands: arbitrary units.
Human-inspired topology, NOT a fitted human neuron reconstruction.
No dense matrix multiplication; local tree solver, adjacency lists, event queue.
"""
from __future__ import annotations
import math, json, time, argparse
from pathlib import Path
import numpy as np
from numba import njit

TYPES = ('L23_PYR','L4_EXC','L5_PYR','L6_PYR','PV','SST','VIP','LAMP5')
COUNTS = (36,20,16,8,8,6,4,2)
COMPARTMENTS = ('soma','basal','proximal_dendrite','distal_dendrite','AIS')
CHANNELS = ('NaT','NaP','Kdr','KA','KM','HCN','CaL','CaT','SK','BK','leak')
SYN = ('AMPA','NMDA','Kainate','GABA_A','GABA_B')
FIELDS = ('ACh','DA','NE','5HT','Histamine','ATP','Adenosine','Endocannabinoid','NO','SST','VIP','NPY','CCK','Opioid','Orexin','Oxytocin','Vasopressin','SubstanceP','D_serine','Glycine','Glutamate','GABA')
# effect index: KM, HCN, GIRK, release, plasticity, nAChR, P2X, 5HT3, GlyR, NMDAR coagonist, Ca, mGluR
EFFECTS = ('KM','HCN','GIRK','release','plasticity','nAChR','P2X','5HT3','GlyR','NMDA_coagonist','Ca','mGluR')
# Hypothetical signs/gains/affinities for one reduced circuit, not measured receptor densities.
# Absolute occupancy for direct ligand-gated currents, baseline-subtracted for modulation.
RECEPTORS = (
 ('M1','ACh',.3,70,'KM',-.65),('M2','ACh',.35,100,'release',-.45),('nAChR','ACh',.6,8,'nAChR',.035),
 ('D1_like','DA',.3,150,'plasticity',.8),('D2_like','DA',.4,130,'GIRK',.018),
 ('alpha1','NE',.4,100,'KM',-.4),('alpha2','NE',.2,120,'release',-.45),('beta','NE',.6,180,'HCN',.5),
 ('5HT1A','5HT',.3,120,'GIRK',.025),('5HT2A','5HT',.5,130,'KM',-.35),('5HT3','5HT',.8,8,'5HT3',.02),
 ('H1','Histamine',.4,110,'KM',-.3),('H3','Histamine',.4,140,'release',-.3),
 ('P2X','ATP',.7,12,'P2X',.03),('A1','Adenosine',.4,80,'release',-.6),('A1_GIRK','Adenosine',.5,100,'GIRK',.02),
 ('CB1','Endocannabinoid',.3,100,'release',-.7),('sGC_proxy','NO',.3,120,'plasticity',.35),
 ('SSTR','SST',.4,130,'GIRK',.022),('VPAC','VIP',.4,120,'HCN',.3),('Y2','NPY',.4,140,'release',-.4),
 ('CCK2','CCK',.5,100,'KM',-.2),('MOR','Opioid',.3,150,'GIRK',.03),('OX1','Orexin',.5,160,'KM',-.4),
 ('OXTR','Oxytocin',.5,150,'Ca',.25),('V1a','Vasopressin',.5,150,'Ca',.2),('NK1','SubstanceP',.5,130,'KM',-.35),
 ('NMDAR_D_serine','D_serine',.2,40,'NMDA_coagonist',.7),('GlyR','Glycine',.8,10,'GlyR',.003),('NMDAR_glycine','Glycine',.2,50,'NMDA_coagonist',.3),
 ('mGluR1_5','Glutamate',.6,100,'mGluR',.03),('mGluR2_3','Glutamate',.7,100,'release',-.25),('GABA_B_extra','GABA',.6,100,'GIRK',.018),
)
# Five-compartment rooted tree; interneurons use reduced dendritic branches, not an anatomical apical tuft.
PARENT = np.array([-1,0,0,2,0],dtype=np.int64)
RISE=np.array([.3,3.,.8,.5,10.]); DECAY=np.array([3.,75.,12.,8.,150.])
# Maximize exp(-t/decay)-exp(-t/rise) to normalize to a unit peak.
TP=RISE*DECAY/(DECAY-RISE)*np.log(DECAY/RISE)
NORM=1/(np.exp(-TP/DECAY)-np.exp(-TP/RISE))


def build(seed=100,connected=True):
    rng=np.random.default_rng(seed)
    ty=np.repeat(np.arange(8),COUNTS); N=len(ty); C=5
    exc=ty<4
    layer=np.array([2.5,4.,5.,6.,3.5,4.5,2.5,1.5])[ty]
    xy=rng.uniform(0,250,(N,2)); xyz=np.c_[xy,layer*120+rng.normal(0,20,N)]
    zones=(np.minimum(4,(xy[:,0]/50).astype(int))+5*np.minimum(1,(xy[:,1]/125).astype(int))).astype(np.int64)
    # Absolute capacitance and conductances; all are illustrative, not fitted to specimens.
    cap=np.tile([65.,55.,50.,45.,9.],(N,1))*rng.lognormal(0,.12,(N,1))
    cap[ty==2]*=1.45;cap[~exc]*=.65
    volume=cap*35.0 # fL, rough effective volume per pF, chosen for reduced ion balance
    axial=np.tile([0.,9.,8.,4.,20.],(N,1))*rng.lognormal(0,.1,(N,1));axial[~exc,1:4]*=.75
    # gmax / C, ms^-1. Distinct soma/dendrites/AIS channel distributions.
    dens=np.array([
        [65,.04,18,.20,.12,.035,.035,.015,.10,.25,.065],
        [7,.035,4,.55,.06,.065,.09,.045,.10,.12,.06],
        [4,.04,3,.5,.06,.09,.14,.045,.12,.15,.05],
        [2,.035,2,.4,.04,.12,.22,.07,.13,.14,.045],
        [115,.06,28,.15,.05,.005,.015,.008,.03,.12,.07],
    ])
    g=cap[:,:,None]*dens[None,:,:]*rng.lognormal(0,.1,(N,5,11))
    for i,t in enumerate(ty):
        if t==4: # fast spiking, less slow adaptation
            g[i,:,2]*=1.65;g[i,:,4]*=.25;g[i,:,8]*=.3;g[i,:,0]*=1.15
        if t==5:g[i,:,4]*=1.7;g[i,:,8]*=1.3
        if t==6:g[i,:,6:8]*=1.3;g[i,:,4]*=.6
        if t==7:g[i,:,3]*=1.5
    # Target-specific contacts, not a fitted human connectome. Multiple contacts per pair.
    edges=[]; gaps=[]
    if connected:
        for i in range(N):
            for j in range(N):
                if i==j:continue
                d=float(np.linalg.norm(xyz[i]-xyz[j]))
                p=(.21 if exc[i] else .33)*math.exp(-d/550)
                if ty[i]==1 and ty[j]==0:p*=1.6
                if ty[i]==6:p*=2.0 if ty[j]==5 else .25
                if ty[i]==5 and not exc[j]:p*=.55
                if ty[i]==4 and exc[j]:p*=1.3
                if rng.random()>=min(.8,p):continue
                for _ in range(1+int(rng.random()<.28)):
                    if exc[i]: comp=int(rng.choice([1,2,3],p=[.5,.32,.18])); w=rng.lognormal(math.log(1.8),.5);U=.25;td=550.;tf=60.
                    elif ty[i]==4:comp=int(rng.choice([0,4,1],p=[.65,.25,.1]));w=rng.lognormal(math.log(3.0),.35);U=.42;td=300.;tf=35.
                    elif ty[i]==5:comp=int(rng.choice([2,3]));w=rng.lognormal(math.log(2.4),.45);U=.14;td=220.;tf=400.
                    elif ty[i]==6:comp=int(rng.choice([0,1]));w=rng.lognormal(math.log(1.8),.4);U=.22;td=300.;tf=100.
                    else:comp=3;w=rng.lognormal(math.log(1.7),.4);U=.22;td=350.;tf=120.
                    if exc[i] and ty[j]==5:U=.1;tf=500.;td=250.
                    # Axonal conduction + transmission delay; 0.25 m/s = 250 um/ms.
                    delay=.6+d/250.+rng.uniform(.1,.7)
                    edges.append((i,j,comp,w,U,td,tf,delay))
                if i<j and ty[i]==ty[j] and ty[i] in (4,5) and rng.random()<.65:
                    gaps.append((i,j,rng.uniform(.3,.8)))
    edges=np.asarray(edges,dtype=np.float64).reshape(-1,8); gaps=np.asarray(gaps,dtype=np.float64).reshape(-1,3)
    # Receptor expression by cell class plus heterogeneity. No fitted human RNA/protein abundance.
    expr=rng.uniform(.55,1.25,(N,len(RECEPTORS)))
    expr[ty!=6,10]*=.25;expr[ty==6,10]*=1.8 # 5HT3 enriched illustrative VIP pathway
    expr[exc,2]*=.6;expr[~exc,2]*=1.3
    expr[exc,28]*=.15 # small glycinergic current in cortex
    expr[:,4]*=np.where(exc,1.,.6)
    receptor=np.array([[FIELDS.index(f),kd,tau,EFFECTS.index(eff),gain] for _,f,kd,tau,eff,gain in RECEPTORS],float)
    # Preliminary calibration against the internal no-input stability criterion only.
    # v0.1 raw pilot had autonomous firing in all cells. No experimental fitting claimed.
    g[:,:,1]*=.45;g[:,:,5]*=.5;g[:,:,10]*=1.45
    for r in range(len(receptor)):
        if int(receptor[r,3]) in (5,6,7):receptor[r,4]*=.15
    return dict(ty=ty,xyz=xyz,zones=zones,cap=cap,volume=volume,axial=axial,g=g,edges=edges,gaps=gaps,expr=expr,receptor=receptor)


def gate_table(dt):
    """Phenomenological mammalian HH-type kinetics, NOT original squid parameters."""
    v=np.linspace(-120,80,2001);s=lambda x:1/(1+np.exp(-x));gauss=lambda c,w:np.exp(-((v-c)/w)**2)
    inf=np.array([s((v+35)/7.8),s(-(v+55)/7),s((v+35)/10),s((v+52)/5),s((v+50)/11),s(-(v+75)/7),s((v+35)/10),s(-(v+82)/7),s((v+20)/7),s((v+57)/6),s(-(v+77)/5)])
    tau=np.array([.065+.16*gauss(-40,20),.5+4.5*s(-(v+40)/8),.65+2.3*gauss(-40,30),.4+1.*gauss(-45,25),.7+1.3*gauss(-50,22),12+20*gauss(-65,20),25+60*gauss(-45,25),30+180*gauss(-80,30),1.5+3*gauss(-30,20),2+5*gauss(-60,25),15+30*gauss(-70,25)])
    # PV fast repolarization; rest of kinetics are shared approximations.
    taupv=tau.copy();taupv[2]*=.55;taupv[1]*=.75
    return inf,1-np.exp(-dt/tau),1-np.exp(-dt/taupv)

@njit(cache=True)
def clip(x,lo,hi):return min(hi,max(lo,x))

@njit(cache=True)
def release_tm(R,u,elapsed,U,td,tf,mod,stochastic):
    R=1-(1-R)*math.exp(-elapsed/td)
    u=u*math.exp(-elapsed/tf)
    u=u+U*(1-u)
    p=clip(u*mod,0.,.98)
    q=p
    if stochastic:
        q=0.
        for _ in range(4):
            if np.random.random()<p:q+=.25
    rel=R*q
    return R-rel,u,rel

@njit(cache=True)
def trace_at(value,elapsed,tau):return value*math.exp(-max(0.,elapsed)/tau)

@njit(cache=True)
def axial_solve(diag,rhs,ax):
    # Hines-style elimination on a five-node tree. No matrix inverse or dense product.
    for c in range(4,0,-1):
        p=PARENT[c];r=ax[c]/diag[c]
        diag[p]-=ax[c]*r;rhs[p]+=r*rhs[c]
    rhs[0]/=diag[0]
    for c in range(1,5):rhs[c]=(rhs[c]+ax[c]*rhs[PARENT[c]])/diag[c]

@njit(cache=True)
def run(ty,zones,cap,volume,axial,g,edges,gaps,expr,receptor,inf,rl,rlpv,dt,duration,seed,
        background,stim,inj,block,learning,stochastic,field_id,field_amp,field_start,field_end,forced,noise_seed,fastmask,write_windows,fast_gain,fast_tau,fast_max,erase_at,fast_initial,depression,burst_gap):
    np.random.seed(seed)
    N=len(ty);E=len(edges);Z=int(zones.max())+1;F=22;R=len(receptor);steps=int(round(duration/dt));slow=max(1,int(round(1/dt)))
    ds=dt*slow;save=slow;nrec=(steps-1)//save+1
    V=np.full((N,5),-68.);gates=np.empty((N,5,11))
    for i in range(N):
        for c in range(5):gates[i,c]=inf[:,520]
    na=np.full((N,5),12.);ki=np.full((N,5),140.);cl=np.full((N,5),7.);ca=np.full((N,5),.05);atp=np.ones(N)
    ko=np.full(Z,3.5);glia=np.full(Z,.1);glu_uptake=np.zeros(Z);k_uptake=np.zeros(Z);glia_k=np.zeros(Z)
    # Dimensionless baseline concentrations and removal time constants.
    base=np.array([.08,.03,.04,.04,.03,.02,.08,.015,.01,.01,.01,.01,.01,.01,.015,.01,.01,.01,.35,.15,.02,.02])
    tauF=np.array([80.,250.,180.,220.,250.,35.,250.,180.,50.,450.,450.,500.,450.,500.,600.,600.,600.,450.,1000.,1000.,18.,45.])
    field=np.empty((Z,F));occ=np.empty((N,R));occ0=np.empty((N,R));effect=np.zeros((N,12))
    for z in range(Z):field[z]=base
    for i in range(N):
        for r in range(R):
            f=int(receptor[r,0]);occ0[i,r]=base[f]/(base[f]+receptor[r,1]);occ[i,r]=occ0[i,r]
    # Aggregate receptor conductances by post-cell compartment, two states per receptor.
    sr=np.zeros((N,5,5));sd=np.zeros_like(sr);rdec=np.exp(-dt/RISE);ddec=np.exp(-dt/DECAY)
    weights=edges[:,3].copy();initial=weights.copy();resource=np.ones(E);util=np.zeros(E);last_arr=np.full(E,-1e6)
    pretrace=np.zeros(E);lastpre=np.full(E,-1e6);posttrace=np.zeros(N);lastpost=np.full(N,-1e6);elig=np.zeros(E);rate=np.zeros(N)
    # CSR adjacency for outgoing and incoming chemical contacts.
    outcount=np.zeros(N,np.int64);incount=np.zeros(N,np.int64)
    for e in range(E):outcount[int(edges[e,0])]+=1;incount[int(edges[e,1])]+=1
    outptr=np.zeros(N+1,np.int64);inptr=np.zeros(N+1,np.int64)
    for i in range(N):outptr[i+1]=outptr[i]+outcount[i];inptr[i+1]=inptr[i]+incount[i]
    outidx=np.empty(E,np.int64);inidx=np.empty(E,np.int64);op=outptr[:-1].copy();ip=inptr[:-1].copy();delay=np.ones(E,np.int64)
    for e in range(E):
        i=int(edges[e,0]);j=int(edges[e,1]);outidx[op[i]]=e;op[i]+=1;inidx[ip[j]]=e;ip[j]+=1;delay[e]=max(1,int(round(edges[e,7]/dt)))
    Q=2 if E==0 else int(delay.max())+1
    queue=np.empty((Q,max(1,E)),np.int64);qc=np.zeros(Q,np.int64)
    # Background random stream pre-generated with a separate seed to match interventions.
    np.random.seed(noise_seed);extu=np.random.random((steps,N,2)).astype(np.float32);np.random.seed(seed)
    spike=np.zeros((steps,N),np.uint8);lastsp=np.full(N,-1000.);arrivals=0;success=0;totalrelease=0.;gap_abs=0.
    diag=np.empty(5);rhs=np.empty(5);gapcur=np.zeros(N);currNa=np.empty(5);currK=np.empty(5);currCl=np.empty(5);currCa=np.empty(5);pump=np.empty(5)
    vhist=np.empty((nrec,N,5),np.float32);cahist=np.empty((nrec,N,5),np.float32);khist=np.empty((nrec,Z),np.float32);fhist=np.empty((nrec,Z,F),np.float32);ahist=np.empty((nrec,N),np.float32);ghist=np.empty((nrec,Z),np.float32);ohist=np.empty((nrec,R),np.float32);ihist=np.empty((nrec,N,5,4),np.float32)
    fieldadd=np.zeros((Z,F));kadd=np.zeros(Z);metacost=np.zeros(N);spcount=np.zeros(N,np.int64);peak=np.full((N,5),-100.);vmin=np.full((N,5),100.)
    # Spine calcium proxy (uM), release trace and calcium-gated synaptic tag.
    # Distinct state for every excitatory synaptic contact; no dense operation.
    spine_ca=np.full(E,.05);spine_last=np.full(E,-1e6)
    tag=np.zeros(E);release_trace=np.zeros(E);tag_last=np.full(E,-1e6)
    # Added fast conductance (nS) and presynaptic arrival trace.
    fast=fast_initial.copy();fast_last=np.zeros(E);fast_pre=np.zeros(E);fast_pre_last=np.zeros(E);burst_last=np.full(E,-1e6)
    invalid=0
    for step in range(steps):
        t=step*dt;slot=step%Q
        writing=False
        for wi in range(len(write_windows)):
            if write_windows[wi,0]<=t<write_windows[wi,1]:writing=True
        if erase_at>=0 and step==int(round(erase_at/dt)):
            fast[:]=0.;fast_pre[:]=0.

        if step%slow==0:
            oldfield=field.copy();oldko=ko.copy()
            for z in range(Z):
                # Exchange among nearest adjacent extracellular zones, plus open reservoir clearance.
                for f in range(F):
                    diff=0.
                    if z%5>0:diff+=oldfield[z-1,f]-oldfield[z,f]
                    if z%5<4:diff+=oldfield[z+1,f]-oldfield[z,f]
                    if z%10>=5:diff+=oldfield[z-5,f]-oldfield[z,f]
                    if z%10<5:diff+=oldfield[z+5,f]-oldfield[z,f]
                    source=field_amp if f==field_id and field_start<=t<field_end else 0.
                    field[z,f]=max(0.,oldfield[z,f]+ds*((base[f]-oldfield[z,f])/tauF[f]+.004*diff+source)+fieldadd[z,f]);fieldadd[z,f]=0.
                # Astrocytic glutamate uptake and K buffering; reduced calcium proxy, not a molecular astrocyte.
                uptake=ds*.018*field[z,20]*(1+.4*glia[z]);field[z,20]=max(0.,field[z,20]-uptake);glu_uptake[z]+=uptake
                conv=ds*.012*field[z,5];field[z,5]-=conv;field[z,6]+=conv
                glia[z]+=ds*((.1+1.2*field[z,20]/(.3+field[z,20])-glia[z])/250.)
                dk=0.
                if z%5>0:dk+=oldko[z-1]-oldko[z]
                if z%5<4:dk+=oldko[z+1]-oldko[z]
                if z%10>=5:dk+=oldko[z-5]-oldko[z]
                if z%10<5:dk+=oldko[z+5]-oldko[z]
                uptakeK=ds*.035*max(0.,oldko[z]-3.5)*(1+.4*glia[z]);returnK=ds*glia_k[z]/1000.;glia_k[z]+=uptakeK-returnK;k_uptake[z]+=uptakeK
                ko[z]=clip(oldko[z]+kadd[z]+ds*(.006*dk+(3.5-oldko[z])/450.)-uptakeK+returnK,2.,12.);kadd[z]=0.
            effect[:]=0.
            for i in range(N):
                z=zones[i]
                for r in range(R):
                    f=int(receptor[r,0]);ef=int(receptor[r,3]);target=field[z,f]/(field[z,f]+receptor[r,1]);occ[i,r]+=(target-occ[i,r])*(1-math.exp(-ds/receptor[r,2]));value=occ[i,r] if 5<=ef<=9 else occ[i,r]-occ0[i,r];effect[i,ef]+=value*expr[i,r]*receptor[r,4]
                atp[i]=clip(atp[i]+ds*(1-atp[i])/500.-metacost[i],.2,1.);metacost[i]=0.
                rate[i]*=math.exp(-ds/250.)
            if learning:
                for e in range(E):
                    i=int(edges[e,0]);j=int(edges[e,1]);elig[e]*=math.exp(-ds/500.)
                    if ty[i]<4:
                        mod=clip(.2+effect[j,4],-.5,2.);weights[e]=clip(weights[e]+ds*.002*mod*elig[e],.25*initial[e],4*initial[e])
                    else:weights[e]=clip(weights[e]+ds*.000002*(rate[j]-6.)*rate[i],.25*initial[e],4*initial[e])
        # Decay receptor gates, then deliver scheduled action-potential arrivals.
        sr*=rdec;sd*=ddec
        for q in range(qc[slot]):
            e=queue[slot,q];i=int(edges[e,0]);j=int(edges[e,1]);c=int(edges[e,2]);arrivals+=1
            resource[e],util[e],rel=release_tm(resource[e],util[e],t-last_arr[e],edges[e,4],edges[e,5],edges[e,6],clip(1+effect[i,3]+.5*effect[j,3],.05,1.8),stochastic);last_arr[e]=t
            if rel>0.:success+=1;totalrelease+=rel
            if fastmask[e]:
                fast[e]*=math.exp(-(t-fast_last[e])/fast_tau);fast_last[e]=t
                if writing:
                    # Local transmitter-triggered depression at the beginning of a new burst.
                    if rel>0 and t-burst_last[e]>burst_gap:
                        fast[e]*=(1.-depression)
                    if rel>0:burst_last[e]=t
                    fast_pre[e]=fast_pre[e]*math.exp(-(t-fast_pre_last[e])/12.)+rel
                    fast_pre_last[e]=t
            amp=(weights[e]+fast[e])*rel
            if ty[i]<4:
                elapsed=max(0.,t-spine_last[e]);spine_ca[e]=.05+(spine_ca[e]-.05)*math.exp(-elapsed/45.)
                # Ligand release and local Mg unblock, with dendritic calcium as a proxy for backpropagating activity.
                unblock=1./(1.+.28*math.exp(-.062*V[j,c]))
                spine_ca[e]=clip(spine_ca[e]+.35*rel*unblock+.15*max(0.,ca[j,c]-.05),.05,5.)
                spine_last[e]=t
                elapsed_tag=max(0.,t-tag_last[e]);dec=math.exp(-elapsed_tag/500.)
                release_trace[e]=release_trace[e]*dec+rel
                tag[e]=tag[e]*dec+rel*(.75+.5*spine_ca[e]/(.10+spine_ca[e]))
                tag_last[e]=t
            if ty[i]<4:
                for k in range(3):
                    v0=amp*NORM[k]*(1. if k==0 else (.45 if k==1 else .12));sr[j,c,k]+=v0;sd[j,c,k]+=v0
                fieldadd[zones[j],20]+=.003*rel
            else:
                for k in range(3,5):
                    v0=amp*NORM[k]*(1. if k==3 else .16);sr[j,c,k]+=v0;sd[j,c,k]+=v0
                fieldadd[zones[j],21]+=.002*rel
            if learning and ty[i]<4:
                elig[e]-=.012*trace_at(posttrace[j],t-lastpost[j],25.);pretrace[e]=trace_at(pretrace[e],t-lastpre[e],20.)+1.;lastpre[e]=t
        qc[slot]=0
        # Forced presynaptic event protocol (for tests); forced entries are spike times and neuron IDs.
        # Regular spikes are generated only by voltage crossing at the AIS below.
        for fi in range(len(forced)):
            if int(round(forced[fi,0]/dt))==step:
                i=int(forced[fi,1])
                for p in range(outptr[i],outptr[i+1]):
                    e=outidx[p];q=(step+delay[e])%Q;queue[q,qc[q]]=e;qc[q]+=1
        gapcur[:]=0.
        for gi in range(len(gaps)):
            i=int(gaps[gi,0]);j=int(gaps[gi,1]);ig=block[5]*gaps[gi,2]*(V[j,0]-V[i,0]);gapcur[i]+=ig;gapcur[j]-=ig;gap_abs+=abs(ig)*dt
        for i in range(N):
            # Distinct open-system sensory/background input, not counted among internal contacts.
            if background>0:
                freq=background*(160. if ty[i]<4 else 210.)
                if stim and 300<=t<550 and ty[i]==1:freq+=300.
                if extu[step,i,0]<freq*dt/1000:
                    c=1 if step%2 else 2;sr[i,c,0]+=3.2*NORM[0];sd[i,c,0]+=3.2*NORM[0];sr[i,c,1]+=1.2*NORM[1];sd[i,c,1]+=1.2*NORM[1]
                if extu[step,i,1]<background*45*dt/1000:
                    sr[i,0,3]+=3.0*NORM[3];sd[i,0,3]+=3.0*NORM[3]
            oldais=V[i,4];z=zones[i];rlt=rlpv if ty[i]==4 else rl
            for c in range(5):
                v=V[i,c];lv=clip((v+120.)*10.,0.,1999.999999);ix=int(lv);frac=lv-ix
                # Rush-Larsen gate updates, using voltage interpolation table.
                for k in range(11):
                    target=inf[k,ix]*(1-frac)+inf[k,ix+1]*frac;coef=rlt[k,ix]*(1-frac)+rlt[k,ix+1]*frac;gates[i,c,k]+=(target-gates[i,c,k])*coef
                m,h,n,p,a,b,mm,rr,l,ct,ht=gates[i,c]
                ena=26.73*math.log(145./na[i,c]);ek=26.73*math.log(ko[z]/ki[i,c]);ecl=26.73*math.log(cl[i,c]/130.);eca=13.365*math.log(2000./ca[i,c]);cc=ca[i,c]
                gn=(g[i,c,0]*m*m*m*h+g[i,c,1]*p);gk=g[i,c,2]*n**4+g[i,c,3]*a**3*b+g[i,c,4]*mm*clip(1+effect[i,0],.2,2.)+g[i,c,8]*cc**2/(cc**2+.35**2)+g[i,c,9]*cc/(cc+1.5)/(1+math.exp(-(v+15)/12.))
                gh=g[i,c,5]*rr*clip(1+effect[i,1],.2,2.);gca=(g[i,c,6]*l*l+g[i,c,7]*ct*ct*ht)*clip(1+effect[i,10],.25,3.)
                # Mg block and co-agonist proxy; NMDA has a Ca component in ion accounting.
                ga=block[0]*max(0.,sd[i,c,0]-sr[i,c,0]);gnm=block[1]*max(0.,sd[i,c,1]-sr[i,c,1])/(1+.28*math.exp(-.062*v))*clip(.3+effect[i,9],.1,1.2)
                gka=block[2]*max(0.,sd[i,c,2]-sr[i,c,2]);gi=block[3]*max(0.,sd[i,c,3]-sr[i,c,3]);gb=block[4]*max(0.,sd[i,c,4]-sr[i,c,4])
                # Direct ligand-gated extrasynaptic proxies; GIRK and mGluR effective currents.
                gex=cap[i,c]*(effect[i,5]+effect[i,6]+effect[i,7]+max(0.,effect[i,11]));gcl=gi+cap[i,c]*effect[i,8];gk+=gb+cap[i,c]*max(0.,effect[i,2]);gcat=gnm*.08;ge=ga+gka+gnm-gcat+gex
                gleak=g[i,c,10];el=-69. if ty[i]<4 else -67.5
                pump[c]=.12*cap[i,c]*(na[i,c]/12.)**2/(.5+(na[i,c]/12.)**2)*ko[z]/(ko[z]+2.)*atp[i]
                # Implicit voltage update for all membrane conductances and local axial tree.
                total=gn+gk+gh+gca+gcat+ge+gcl+gleak;source=gn*ena+gk*ek+gh*(-34.)+(gca+gcat)*eca+gcl*ecl+gleak*el-pump[c]
                if c==0:source+=gapcur[i]
                for k in range(inj.shape[1]):
                    if int(inj[i,k,0])==c and inj[i,k,1]<=t<inj[i,k,2]:source+=inj[i,k,3]
                diag[c]=cap[i,c]/dt+total;rhs[c]=cap[i,c]*v/dt+source
                # Ionic flux approximations. Mixed-cation conductances partitioned by fixed fraction for ion balance.
                currNa[c]=gn*(v-ena)+.65*ge*v+.5*gh*(v+34.)
                currK[c]=gk*(v-ek)+.35*ge*v+.5*gh*(v+34.)
                currCl[c]=gcl*(v-ecl);currCa[c]=(gca+gcat)*(v-eca)
                # Save per-ion currents at sample points, prior to voltage solve.
                if step%save==0:
                    ihist[step//save,i,c,0]=currNa[c];ihist[step//save,i,c,1]=currK[c];ihist[step//save,i,c,2]=currCa[c];ihist[step//save,i,c,3]=currCl[c]
            for c in range(1,5):diag[c]+=axial[i,c];diag[PARENT[c]]+=axial[i,c]
            axial_solve(diag,rhs,axial[i]);V[i]=rhs
            for c in range(5):
                if not math.isfinite(V[i,c]) or abs(V[i,c])>150:invalid+=1
                peak[i,c]=max(peak[i,c],V[i,c]);vmin[i,c]=min(vmin[i,c],V[i,c])
                kf=.010364/volume[i,c];na[i,c]=clip(na[i,c]+dt*(-kf*(currNa[c]+3*pump[c])+(12-na[i,c])/5000.),5.,45.)
                ki[i,c]=clip(ki[i,c]+dt*(-kf*(currK[c]-2*pump[c])+(140-ki[i,c])/5000.),100.,155.)
                cl[i,c]=clip(cl[i,c]+dt*(kf*currCl[c]+(7-cl[i,c])/1500.),3.,25.)
                # effective Ca buffer fraction 0.015; Ca units micromolar; removal toward 0.05 uM
                ca[i,c]=clip(ca[i,c]+dt*(-1000*kf*.5*.015*currCa[c]+(.05-ca[i,c])/80.),.005,30.)
                # K balance in open extracellular zone, rough effective volume 60,000 fL.
                kadd[z]+=dt*.010364*(currK[c]-2*pump[c])/60000.
                metacost[i]+=dt*pump[c]*2e-8
            if oldais<-15<=V[i,4] and t-lastsp[i]>1.2:
                spike[step,i]=1;lastsp[i]=t;spcount[i]+=1;rate[i]+=4.
                for p in range(outptr[i],outptr[i+1]):
                    e=outidx[p];q=(step+delay[e])%Q;queue[q,qc[q]]=e;qc[q]+=1
                if learning:
                    for p in range(inptr[i],inptr[i+1]):
                        e=inidx[p]
                        if ty[int(edges[e,0])]<4:elig[e]+=.010*trace_at(pretrace[e],t-lastpre[e],20.)
                    posttrace[i]=trace_at(posttrace[i],t-lastpost[i],25.)+1.;lastpost[i]=t
                if writing and fast_gain>0:
                    for pp in range(inptr[i],inptr[i+1]):
                        ee=inidx[pp]
                        if fastmask[ee]:
                            fast[ee]*=math.exp(-(t-fast_last[ee])/fast_tau);fast_last[ee]=t
                            trace=fast_pre[ee]*math.exp(-(t-fast_pre_last[ee])/12.)
                            fast[ee]+=fast_gain*trace*(1.-fast[ee]/fast_max)
                            fast[ee]=clip(fast[ee],0.,fast_max)
                # Slow activity-dependent local chemical source proxies; not stoichiometric secretion.
                fieldadd[z,5]+=.0004;fieldadd[z,7]+=.00015*max(0.,ca[i,0]-.1);fieldadd[z,8]+=.0001*ca[i,0]
                if ty[i]==5:fieldadd[z,9]+=.0007
                if ty[i]==6:fieldadd[z,10]+=.0007
                if ty[i]==7:fieldadd[z,11]+=.0005
            if step%save==0:vhist[step//save,i]=V[i];cahist[step//save,i]=ca[i];ahist[step//save,i]=atp[i]
        if step%save==0:
            khist[step//save]=ko;fhist[step//save]=field;ghist[step//save]=glia
            for r in range(R):ohist[step//save,r]=occ[:,r].mean()
    for e in range(E):
        elapsed=max(0.,duration-tag_last[e]);dec=math.exp(-elapsed/500.)
        release_trace[e]*=dec;tag[e]*=dec
        spine_ca[e]=.05+(spine_ca[e]-.05)*math.exp(-max(0.,duration-spine_last[e])/45.)
    for e in range(E):
        fast[e]*=math.exp(-max(0.,duration-fast_last[e])/fast_tau)
    return spike,vhist,cahist,khist,fhist,ahist,ghist,ohist,ihist,weights,initial,resource,util,peak,vmin,spcount,arrivals,success,totalrelease,invalid,gap_abs,glu_uptake,k_uptake,spine_ca,tag,release_trace,fast


def simulate(net,*,dt=.05,duration=1000.,seed=100,background=.5,stim=True,inj=None,block=None,learning=True,stochastic=True,field_id=-1,field_amp=0.,field_start=250.,field_end=550.,forced=None,noise_seed=1234,fastmask=None,write_windows=None,fast_gain=10.,fast_tau=2500.,fast_max=20.,erase_at=-1.,fast_initial=None,depression=0.,burst_gap=40.):
    if inj is None:inj=np.zeros((len(net['ty']),1,4))
    if block is None:block=np.ones(6)
    if forced is None:forced=np.zeros((0,2))
    if fastmask is None:fastmask=np.zeros(len(net['edges']),np.bool_)
    if write_windows is None:write_windows=np.zeros((0,2))
    fastmask=np.asarray(fastmask,dtype=np.bool_);write_windows=np.asarray(write_windows,dtype=np.float64).reshape(-1,2)
    if fastmask.shape!=(len(net['edges']),) or fast_gain<0 or fast_tau<=0 or fast_max<=0:raise ValueError('invalid fast plasticity configuration')

    if fast_initial is None:fast_initial=np.zeros(len(net['edges']))
    fast_initial=np.asarray(fast_initial,dtype=np.float64)
    if fast_initial.shape!=fastmask.shape or not np.isfinite(fast_initial).all() or np.any(fast_initial<0) or np.any(fast_initial>fast_max) or np.any(fast_initial[~fastmask]!=0):raise ValueError('invalid initial conductance')
    if not 0<=depression<=1 or burst_gap<=0:raise ValueError('invalid depression parameters')
    if not (dt>0 and duration>0 and dt<=.1):raise ValueError('Use 0 < dt <= 0.1 ms')
    # To avoid an event queue overflow, forced and spontaneous spiking are not combined on same presynaptic cell.
    args=[net[k] for k in ('ty','zones','cap','volume','axial','g','edges','gaps','expr','receptor')];args+=list(gate_table(dt));t=time.perf_counter()
    r=run(*args,dt,duration,seed,background,stim,inj,block,learning,stochastic,field_id,field_amp,field_start,field_end,forced,noise_seed,fastmask,write_windows,fast_gain,fast_tau,fast_max,erase_at,fast_initial,depression,burst_gap)
    names='spike v ca ko fields atp glia occupancy ion_current weights initial resource util peak vmin spcount arrivals success release invalid gap_integral glu_uptake k_uptake spine_ca tag release_trace fast'.split()
    result=dict(zip(names,r));result['seconds']=time.perf_counter()-t;result['dt']=dt;result['duration']=duration;result['sample_ms']=max(1,int(round(1/dt)))*dt
    return result


def stats(net,r):
    t=np.arange(len(r['spike']))*r['dt'];s=r['spike'];ty=net['ty'];sec=r['duration']/1000
    rates={TYPES[k]:float(s[:,ty==k].sum()/(sec*(ty==k).sum())) for k in range(8)}
    early=(t>=100)&(t<300);during=(t>=300)&(t<550);late=(t>=600)&(t<min(1000,r['duration']))
    win=lambda a:float(s[a].sum()/(100*max(1,a.sum())*r['dt']/1000))
    w=r['weights'];initial=r['initial']
    return dict(neurons=100,compartments=500,chemical_contacts=len(net['edges']),gap_pairs=len(net['gaps']),spikes=int(s.sum()),rate_hz=float(s.sum()/100/sec),rates_by_type=rates,rate_pre=win(early),rate_stim=win(during),rate_post=win(late),active_cells=int((r['spcount']>0).sum()),peak_mV=float(r['peak'].max()),min_mV=float(r['vmin'].min()),rest_final_soma_mV=float(r['v'][-1,:,0].mean()),max_ca_uM=float(r['ca'].max()),K_range_mM=[float(r['ko'].min()),float(r['ko'].max())],min_atp_proxy=float(r['atp'].min()),arrivals=int(r['arrivals']),successful_releases=int(r['success']),release_fraction=float(r['success']/max(1,r['arrivals'])),weight_mean_abs_relative_change=float(np.mean(np.abs(w-initial)/initial)) if len(w) else 0.,weights_changed=int((np.abs(w-initial)>1e-9).sum()),gap_abs_pA_ms=float(r['gap_integral']),glutamate_uptake=float(r['glu_uptake'].sum()),potassium_buffer_uptake=float(r['k_uptake'].sum()),invalid_steps=int(r['invalid']),seconds=r['seconds'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--duration',type=float,default=1000);p.add_argument('--dt',type=float,default=.05);p.add_argument('--seed',type=int,default=100);p.add_argument('--out',type=Path,default=Path('run.npz'));a=p.parse_args();n=build(a.seed);r=simulate(n,dt=a.dt,duration=a.duration,seed=a.seed);print(json.dumps(stats(n,r),indent=2));np.savez_compressed(a.out,**r)
