// V20: 8-compartment conductance network. Approximate reduced model, NOT calibrated human tissue.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <omp.h>
namespace {
constexpr int C=8,G=11,Q=24,F=22,LR=16,BR=64; constexpr float DT=.1f;
constexpr int parent[C]={-1,0,0,0,0,4,4,5};
constexpr float cap[C]={1.f,.18f,.8f,.8f,.7f,.5f,.5f,.35f};
constexpr float ax[C]={0,1.0f,.35f,.35f,.32f,.23f,.23f,.15f};
constexpr float dens[C][G]={
{65,.018,18,.20,.12,.018,.035,.015,.10,.25,.10},
{115,.027,28,.15,.05,.003,.015,.008,.03,.12,.11},
{7,.016,4,.55,.06,.033,.09,.045,.10,.12,.09},
{7,.016,4,.55,.06,.033,.09,.045,.10,.12,.09},
{4,.018,3,.50,.06,.045,.14,.045,.12,.15,.08},
{2,.016,2,.40,.04,.06,.22,.07,.13,.14,.075},
{2,.016,2,.40,.04,.06,.22,.07,.13,.14,.075},
{2,.016,2,.40,.04,.06,.22,.07,.13,.14,.075}};
// V1 field identities. Concentrations are dimensionless proxies; not a mass-balanced pharmacological model.
constexpr float base[F]={.08,.03,.04,.04,.03,.02,.08,.015,.01,.01,.01,.01,.01,.01,.015,.01,.01,.01,.35,.15,.02,.02};
constexpr float tau[F]={80,250,180,220,250,35,250,180,50,450,450,500,450,500,600,600,600,450,1000,1000,18,45};
struct Gate {float inf[G],a[G];};
struct Comp {float v,na,ki,cl,ca,revNa,revK,revCl,revCa,g[G],s[5];};
struct Mod {float km,hcn,girk,release,plastic,direct,coag,camod,gly;};
constexpr int R36=33;struct Receptor36 {int field,effect;float kd,tau,gain;};
constexpr Receptor36 receptors36[R36]={{0,0,0.30000000f,70.00000000f,-0.65000000f},{0,3,0.35000000f,100.00000000f,-0.45000000f},{0,5,0.60000000f,8.00000000f,0.03500000f},{1,4,0.30000000f,150.00000000f,0.80000000f},{1,2,0.40000000f,130.00000000f,0.01800000f},{2,0,0.40000000f,100.00000000f,-0.40000000f},{2,3,0.20000000f,120.00000000f,-0.45000000f},{2,1,0.60000000f,180.00000000f,0.50000000f},{3,2,0.30000000f,120.00000000f,0.02500000f},{3,0,0.50000000f,130.00000000f,-0.35000000f},{3,7,0.80000000f,8.00000000f,0.02000000f},{4,0,0.40000000f,110.00000000f,-0.30000000f},{4,3,0.40000000f,140.00000000f,-0.30000000f},{5,6,0.70000000f,12.00000000f,0.03000000f},{6,3,0.40000000f,80.00000000f,-0.60000000f},{6,2,0.50000000f,100.00000000f,0.02000000f},{7,3,0.30000000f,100.00000000f,-0.70000000f},{8,4,0.30000000f,120.00000000f,0.35000000f},{9,2,0.40000000f,130.00000000f,0.02200000f},{10,1,0.40000000f,120.00000000f,0.30000000f},{11,3,0.40000000f,140.00000000f,-0.40000000f},{12,0,0.50000000f,100.00000000f,-0.20000000f},{13,2,0.30000000f,150.00000000f,0.03000000f},{14,0,0.50000000f,160.00000000f,-0.40000000f},{15,10,0.50000000f,150.00000000f,0.25000000f},{16,10,0.50000000f,150.00000000f,0.20000000f},{17,0,0.50000000f,130.00000000f,-0.35000000f},{18,9,0.20000000f,40.00000000f,0.70000000f},{19,8,0.80000000f,10.00000000f,0.00300000f},{19,9,0.20000000f,50.00000000f,0.30000000f},{20,11,0.60000000f,100.00000000f,0.03000000f},{20,3,0.70000000f,100.00000000f,-0.25000000f},{21,2,0.60000000f,100.00000000f,0.01800000f}};
struct Cell {Comp c[C]; Mod mod; float auto_gaba; float rx[F], affinity[F], individual[C][G], rx33[R36], expr33[R36], kd33[R36]; float atp,pre,post,rate,home,spikes,load,kout; int type,zone,gap;};
struct Syn {uint32_t pre;float w,r,u,elig;uint32_t last;uint8_t d,comp,exc,pad;};
struct Zone : Mod {float f[F],ko,glia;};
int bio36=0; float gaba36=0; int auto_link36=-1; float auto_decay36=.9512294f; std::vector<uint64_t> ionic_limits;
int N,H,Z,seed;uint32_t t;int bridge_on=1;bool chem_on=true;std::vector<Gate> tab;std::vector<Cell> cell;std::vector<Syn> loc,br;std::vector<Zone> zone;std::vector<uint8_t> hist,ever;std::vector<float> stim,prev_soma,prev_pre;std::vector<float> decayR,decayU,decayE;
bool index56_ready=false;
std::array<std::vector<uint32_t>,Q> active57;
std::vector<uint64_t> arrivals,releases,bad,changed;std::vector<double> relsum;std::vector<float> minv,maxv;

// Optional V37 extrasynaptic transmitter cycle. Pools are reduced transmitter-
// equivalent amounts, NOT molar concentrations or full elemental chemistry.
struct Pool37 {double free[2],astro[2],gln[2],release[2],uptake[2],recycle[2];};
std::vector<Pool37> pool37;std::vector<double> ves37,cyto37;
std::vector<unsigned> sp37;bool chem37=false,isolated37=false;
float leak_rev37=-69.f,cap_mult37=1.f;
void clear37(){chem37=false;pool37.clear();ves37.clear();cyto37.clear();sp37.clear();isolated37=false;leak_rev37=-69;cap_mult37=1;}
void init_cycle37(){pool37.assign(Z,{});ves37.assign(N,1.);cyto37.assign(N,2.);sp37.assign(N,0);for(auto &p:pool37)for(int k=0;k<2;k++){p.free[k]=2.;p.astro[k]=4.;p.gln[k]=4.;}}
void modulate(Zone &z);
void cycle37(){
 #pragma omp parallel for
 for(int j=0;j<Z;j++){
  auto &p=pool37[j];int counts[2]={};
  for(int i=j*100;i<(j+1)*100;i++){
   int k=cell[i].type<4?0:1;counts[k]++;
   double ca=std::max(0.f,cell[i].c[0].ca);double prob=.06*ca/(.05+ca);
   double rel=std::min(ves37[i],ves37[i]*(prob*sp37[i]+.00002));sp37[i]=0;
   ves37[i]-=rel;p.free[k]+=rel;p.release[k]+=rel;
   double load=std::min(cyto37[i],std::max(0.,1.-ves37[i])*.025*cell[i].atp);cyto37[i]-=load;ves37[i]+=load;
  }
  for(int k=0;k<2;k++){
   double uptake=std::min(p.free[k],(k==0?.45:.18)*p.free[k]/(.4+p.free[k]));
   double to_astro=uptake*(k==0?.85:.35),to_neuron=uptake-to_astro;
   p.free[k]-=uptake;p.astro[k]+=to_astro;p.uptake[k]+=uptake;
   // Reduced GABA shunt / glutamine synthetase path, NOT a stoichiometric reaction network.
   double conversion=p.astro[k]*(k==0?.004:.0025);p.astro[k]-=conversion;p.gln[k]+=conversion;
   double return_amt=counts[k]?p.gln[k]*.006:0;p.gln[k]-=return_amt;p.recycle[k]+=return_amt;
   if(counts[k]){for(int i=j*100;i<(j+1)*100;i++)if((cell[i].type<4?0:1)==k)cyto37[i]+=(to_neuron+return_amt)/counts[k];}
   else p.astro[k]+=to_neuron;
  }
 }
 // Pairwise conservative diffusion over the experimental ordered zone graph.
 for(int j=0;j+1<Z;j++)for(int k=0;k<2;k++){double f=.02*(pool37[j].free[k]-pool37[j+1].free[k]);pool37[j].free[k]-=f;pool37[j+1].free[k]+=f;}
 #pragma omp parallel for
 for(int j=0;j<Z;j++){zone[j].f[20]=float(pool37[j].free[0]/100.);zone[j].f[21]=float(pool37[j].free[1]/100.);modulate(zone[j]);}
}

uint32_t mix(uint32_t x){x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;x^=x>>16;return x;}
float sig(float x){return 1.f/(1.f+std::exp(-x));}float cl(float x,float a,float b){return std::clamp(x,a,b);}float sq(float x){return x*x;}float fourth(float x){return sq(sq(x));}
float occ(float x,float k){return x/(x+k);}
void apply_mod(const float* f,Mod &z){
// Reduced effects from V1 receptor pathways, not individual receptor kinetics.
z.gly=0;z.km=cl(1-.65f*f[0]-.4f*f[2]-.35f*f[3]-.3f*f[4]-.4f*f[14]-.35f*f[17],.2f,2.f);
z.hcn=cl(1+.5f*f[2]+.3f*f[10],.2f,2.f);z.girk=cl(.018f*f[1]+.025f*f[3]+.02f*f[6]+.022f*f[9]+.03f*f[13]+.018f*f[21],0,.15f);
z.release=cl(1-.45f*f[0]-.45f*f[2]-.3f*f[4]-.6f*f[6]-.7f*f[7]-.4f*f[11]-.25f*f[20],.05f,1.8f);z.plastic=cl(.25f+.8f*f[1]+.35f*f[8],0,1.5f);
z.direct=cl(.02f*f[0]+.03f*f[5]+.02f*f[3]+.003f*f[19]+.03f*f[20],0,.1f);z.coag=cl(.8f+.7f*f[18]+.3f*f[19],.1f,1.2f);z.camod=cl(1+.25f*f[15]+.2f*f[16],.25f,3.f);}
void modulate(Zone &z){float f[F];for(int k=0;k<F;k++)f[k]=occ(z.f[k],.35f)-occ(base[k],.35f);apply_mod(f,z);}
void reset_bio36(Cell& b){b.auto_gaba=0;for(float &r:b.rx)r=0;for(float &r:b.rx33)r=0;apply_mod(b.rx,b.mod);}
void modulate33(Cell& b,const Zone& z){static const auto coef=[](){std::array<float,R36> a{};for(int r=0;r<R36;r++)a[r]=-expm1f(-1.f/receptors36[r].tau);return a;}();float e[12]={};for(int r=0;r<R36;r++){const auto &p=receptors36[r];float target=occ(z.f[p.field],b.kd33[r])-occ(base[p.field],b.kd33[r]);b.rx33[r]+=(target-b.rx33[r])*coef[r];e[p.effect]+=b.rx33[r]*b.expr33[r]*p.gain;}auto &m=b.mod;m.km=cl(1+e[0],.2f,2.f);m.hcn=cl(1+e[1],.2f,2.f);m.girk=cl(e[2],0,.15f);m.release=cl(1+e[3],.05f,1.8f);m.plastic=cl(.25f+e[4],0,1.5f);m.direct=cl(e[5]+e[6]+e[7],0,.1f);m.gly=cl(e[8],0,.1f);m.coag=cl(.8f+e[9],.1f,1.2f);m.camod=cl(1+e[10]+e[11],.25f,3.f);}

void make_syn(Syn &s,int p,int i,int k,bool legacy){uint32_t a=mix(uint32_t(i)*1619u+uint32_t(k)*137u+seed*23u);s.pre=p;s.exc=(p%5!=0);s.d=1+a%(Q-1);s.comp=s.exc?2+a%6:((p/5)%4==0?0:2+a%6);s.w=legacy?.005f:(s.exc?.09f:.18f);s.r=1;s.u=0;s.elig=0;s.last=0;}
void reset_comp(Comp &c){c.v=-68;c.na=12;c.ki=140;c.cl=7;c.ca=.05f;c.revNa=26.73f*logf(145.f/12);c.revK=26.73f*logf(3.5f/140);c.revCl=26.73f*logf(7.f/130);c.revCa=13.365f*logf(2000.f/.05f);auto &g=tab[520];for(int k=0;k<G;k++)c.g[k]=g.inf[k];for(float &x:c.s)x=0;}
void receive(Syn &s,Cell &b,int i,const uint8_t *ring,bool learn){if(!ring[((t+Q-s.d)%Q)*N+s.pre])return;arrivals[i]++;uint32_t elapsed=std::min(t-s.last,uint32_t(decayR.size()-1));float U=s.exc?.25f:.42f;
if(chem_on){s.r=1-(1-s.r)*decayR[elapsed];s.u=s.u*decayU[elapsed];s.u+=U*(1-s.u);}else{s.r=1;s.u=U;}
float amp=cl(s.u*(chem_on?(bio36?b.mod.release:zone[b.zone].release):1.f),0,.98f)*s.r;s.r-=amp;s.last=t;relsum[i]+=amp;releases[i]+=amp>0;
float w=s.w*amp;auto &c=b.c[s.comp];if(s.exc){c.s[0]+=w;c.s[1]+=.45f*w;c.s[2]+=.12f*w;}else{c.s[3]+=w;c.s[4]+=.16f*w;}
if(learn&&s.exc){s.elig=cl(s.elig*decayE[elapsed]-.012f*b.post,-.2f,.2f);}
}
}

// V23: a candidate two-stage associative projection embedded in the SAME
// physical solver. Roles are externally allocated, not discovered. Each
// target cell has candidate contacts from every source ensemble of the
// previous role. No answer mapping, class lookup or host routing in advance.
namespace {
constexpr int CL=3, WIDTH=32, ROLES=3;
std::vector<int> chain_ids, chain_slot;
std::vector<Syn> chain_syn;
std::vector<float> chain_joint,chain_marg;
int chain_rows[2]={0,0}, chain_mask=0;
void chain_clear(){chain_ids.clear();chain_slot.clear();chain_syn.clear();chain_joint.clear();chain_marg.clear();chain_rows[0]=chain_rows[1]=0;chain_mask=0;}
void chain_receive(int i,Cell& b){
 if(!chain_mask||chain_slot.empty())return;
 int slot=chain_slot[i]; if(slot<CL*WIDTH)return;
 int link=slot/(CL*WIDTH)-1;
 if(!(chain_mask&(1<<link)))return;
 int start=(slot-CL*WIDTH)*CL*WIDTH;
 for(int k=0;k<CL*WIDTH;k++)receive(chain_syn[start+k],b,i,hist.data(),false);
}
}
extern "C" int chain_init(){
 chain_clear(); if(H<ROLES*CL*100)return -1;
 chain_slot.assign(N,-1);chain_ids.resize(ROLES*CL*WIDTH);
 for(int g=0;g<ROLES*CL;g++)for(int k=0;k<WIDTH;k++){
  int id=g*100+5*(k/4)+1+k%4;
  chain_ids[g*WIDTH+k]=id;chain_slot[id]=g*WIDTH+k;
 }
 chain_syn.resize(2*CL*WIDTH*CL*WIDTH);chain_joint.assign(chain_syn.size(),0);chain_marg.assign(2*ROLES*CL*WIDTH,0);
 for(int j=CL*WIDTH;j<ROLES*CL*WIDTH;j++)for(int k=0;k<CL*WIDTH;k++){
  int link=j/(CL*WIDTH)-1;auto &s=chain_syn[(j-CL*WIDTH)*CL*WIDTH+k];make_syn(s,chain_ids[link*CL*WIDTH+k],chain_ids[j],k,false);s.w=0;s.comp=0;s.d=1+(k%3);s.exc=1;
 }
 return 0;
}
extern "C" void chain_configure(int mask){chain_mask=mask&3;}
extern "C" void chain_observe(int link){
 if(link<0||link>1||chain_ids.empty())return;
 int K=CL*WIDTH,S=ROLES*K;
 for(int j=0;j<S;j++)chain_marg[link*S+j]+=std::min(1.f,cell[chain_ids[j]].spikes);
 for(int j=0;j<K;j++)for(int k=0;k<K;k++){
  int z=(link*K+j)*K+k;
  chain_joint[z]+=std::min(1.f,cell[chain_ids[(link+1)*K+j]].spikes)*std::min(1.f,cell[chain_ids[link*K+k]].spikes);
 }chain_rows[link]++;
}
extern "C" int chain_consolidate(float gain){
 if(chain_rows[0]==0||chain_rows[1]==0)return -1;
 int K=CL*WIDTH,S=ROLES*K;
 for(int link=0;link<2;link++)for(int j=0;j<K;j++)for(int k=0;k<K;k++){
  int z=(link*K+j)*K+k;float n=chain_rows[link];float xy=chain_joint[z]/n;
  float x=chain_marg[link*S+link*K+k]/n,y=chain_marg[link*S+(link+1)*K+j]/n;
  chain_syn[z].w=cl(gain*(xy-x*y),0.f,3.f);
 }
 return 0;
}
extern "C" void chain_weights(float* a,int load){for(size_t i=0;i<chain_syn.size();i++){if(load)chain_syn[i].w=a[i];else a[i]=chain_syn[i].w;}}
extern "C" void chain_indices(int* a){std::copy(chain_ids.begin(),chain_ids.end(),a);}
extern "C" void chain_reset_fast(){for(auto &s:chain_syn){s.r=1;s.u=0;s.elig=0;s.last=t;}}

// V24: configurable sparse associative pathways. Group allocation is engineered.
// Training consumes only co-activity of physically simulated pre/post cells.
// No software classification, lookup, or intermediate stimulus during recall.
namespace {
struct Path24 {int from,to,first; bool enabled; int rows;};
int mr=0,mc=0,mw=0,mk=0; bool menabled=false;
std::vector<int> mids,mslot,mkind;
std::vector<Path24> mpaths;
std::vector<Syn> msyn;
std::vector<float> mjoint,mmarg;
std::vector<std::vector<int>> m_in;
void multi_clear(){mr=mc=mw=mk=0;menabled=false;mids.clear();mslot.clear();mkind.clear();mpaths.clear();msyn.clear();mjoint.clear();mmarg.clear();m_in.clear();}
void multi_receive(int i,Cell& b){if(!menabled||mslot.empty())return;int slot=mslot[i];if(slot<0)return;int role=slot/mk;int dst=slot%mk;for(int link:m_in[role]){auto &p=mpaths[link];if(!p.enabled)continue;int start=p.first+dst*mk;for(int k=0;k<mk;k++)receive(msyn[start+k],b,i,hist.data(),false);}}
}
extern "C" int multi_init(int roles,int classes,int width,int links,const int* from,const int* to,const int* inhibitory,int start_zone){
 multi_clear();if(roles<2||classes<2||width<1||width>32||links<1||start_zone<9||((long long)roles*classes+start_zone)*100>H)return -1;
 mr=roles;mc=classes;mw=width;mk=classes*width;mkind.assign(inhibitory,inhibitory+roles);if(width>20&&std::any_of(mkind.begin(),mkind.end(),[](int x){return x!=0;})){multi_clear();return -3;}mids.resize(roles*mk);mslot.assign(N,-1);m_in.resize(roles);
 for(int r=0;r<roles;r++)for(int c=0;c<classes;c++)for(int k=0;k<width;k++){int ix=(r*classes+c)*width+k;int id=(start_zone+r*classes+c)*100+(mkind[r]?5*k:5*(k/4)+1+k%4);mids[ix]=id;mslot[id]=ix;}
 msyn.resize((size_t)links*mk*mk);mjoint.assign(msyn.size(),0);mmarg.assign((size_t)links*2*mk,0);
 for(int l=0;l<links;l++){if(from[l]<0||to[l]<0||from[l]>=roles||to[l]>=roles||from[l]==to[l]){multi_clear();return -2;}mpaths.push_back({from[l],to[l],l*mk*mk,false,0});m_in[to[l]].push_back(l);
 for(int j=0;j<mk;j++)for(int k=0;k<mk;k++){auto &s=msyn[(l*mk+j)*mk+k];make_syn(s,mids[from[l]*mk+k],mids[to[l]*mk+j],k,false);s.w=0;s.comp=0;s.d=1+k%3;s.exc=!mkind[from[l]];}}
 return 0;
}
extern "C" void multi_enable(int enabled){menabled=enabled!=0;}
extern "C" void multi_link(int l,int enabled){if(l>=0&&l<(int)mpaths.size())mpaths[l].enabled=enabled!=0;}
extern "C" void multi_indices(int* out){std::copy(mids.begin(),mids.end(),out);}
extern "C" void multi_weights(float* out,int load){for(size_t i=0;i<msyn.size();i++){if(load)msyn[i].w=out[i];else out[i]=msyn[i].w;}}
extern "C" void multi_observe(int l){if(l<0||l>=(int)mpaths.size())return;auto &p=mpaths[l];for(int k=0;k<mk;k++){mmarg[(2*l)*mk+k]+=std::min(1.f,cell[mids[p.from*mk+k]].spikes);mmarg[(2*l+1)*mk+k]+=std::min(1.f,cell[mids[p.to*mk+k]].spikes);}for(int j=0;j<mk;j++){float y=std::min(1.f,cell[mids[p.to*mk+j]].spikes);for(int k=0;k<mk;k++)mjoint[p.first+j*mk+k]+=y*std::min(1.f,cell[mids[p.from*mk+k]].spikes);}p.rows++;}
extern "C" int multi_consolidate(float gain){for(auto &p:mpaths)if(!p.rows)return -1;for(int l=0;l<(int)mpaths.size();l++){auto &p=mpaths[l];float n=p.rows;for(int j=0;j<mk;j++)for(int k=0;k<mk;k++){int z=p.first+j*mk+k;float x=mmarg[2*l*mk+k]/n,y=mmarg[(2*l+1)*mk+j]/n;msyn[z].w=cl(gain*(mjoint[z]/n-x*y),0.f,3.f);}}return 0;}
extern "C" void multi_reset_fast(){for(auto &s:msyn){s.r=1;s.u=0;s.elig=0;s.last=t;}}
// V24 operator induction: a declared one-to-one prior, enforced by local
// synapse competition after each observed pair. Unknown pairs remain at prior.
extern "C" int multi_bijective_init(int l,float prior){if(l<0||l>=(int)mpaths.size()||prior<0||prior>3)return -1;auto &p=mpaths[l];for(int z=p.first;z<p.first+mk*mk;z++)msyn[z].w=prior;return 0;}
extern "C" int multi_bijective_update(int l,float strength){if(l<0||l>=(int)mpaths.size()||strength<0||strength>3)return -1;auto &p=mpaths[l];for(int j=0;j<mk;j++)for(int k=0;k<mk;k++){bool x=cell[mids[p.from*mk+k]].spikes>0,y=cell[mids[p.to*mk+j]].spikes>0;if(x||y)msyn[p.first+j*mk+k].w=x&&y?strength:0.f;}return 0;}

// V25: unsupervised competitive structural plasticity, with physical recall.
// Allocation/competition are engineered window-level rules, not a biological
// inhibitory WTA. No category identity is passed to this circuit.
namespace {
int csn=0,ctn=0,cfan=0;bool cenabled=false;
std::vector<int> csrc,cdst,cslot,cuses;std::vector<Syn> csyn;
uint64_t crewired=0,clearned=0;uint32_t crng=1;
uint32_t crand(){crng^=crng<<13;crng^=crng>>17;crng^=crng<<5;return crng;}
void concept_clear(){csn=ctn=cfan=0;cenabled=false;csrc.clear();cdst.clear();cslot.clear();cuses.clear();csyn.clear();crewired=clearned=0;}
void concept_receive(int i,Cell& b){if(!cenabled||cslot.empty())return;int slot=cslot[i];if(slot<0)return;for(int k=0;k<cfan;k++)receive(csyn[slot*cfan+k],b,i,hist.data(),false);}
}
extern "C" int concept_init(int sources,int targets,int fan,int randomseed){
 concept_clear();if(sources<16||targets<2||fan<4||fan>sources||sources>H*4/5||targets>H*4/5)return -1;
 csn=sources;ctn=targets;cfan=fan;crng=uint32_t(randomseed)|1;csrc.resize(csn);cdst.resize(ctn);cslot.assign(N,-1);cuses.assign(ctn,0);csyn.resize(size_t(ctn)*cfan);
 // Spread receptors across all visual zones, and outputs across auditory zones.
 // Select excitatory cell IDs without class-dependent membership.
 int ex=H*4/5;for(int k=0;k<csn;k++){int ix=(long long)k*ex/csn;csrc[k]=5*(ix/4)+1+ix%4;}
 for(int j=0;j<ctn;j++){int ix=(long long)j*ex/ctn;cdst[j]=H+5*(ix/4)+1+ix%4;cslot[cdst[j]]=j;std::vector<int> pool=csrc;
  for(int k=0;k<cfan;k++){int p=k+crand()%(csn-k);std::swap(pool[k],pool[p]);auto &s=csyn[j*cfan+k];make_syn(s,pool[k],cdst[j],k,false);s.w=.45f;s.comp=0;s.d=1+k%3;s.exc=1;}}
 return 0;
}
extern "C" void concept_enable(int yes){cenabled=yes!=0;}
extern "C" void concept_indices(int* a,int* b){std::copy(csrc.begin(),csrc.end(),a);std::copy(cdst.begin(),cdst.end(),b);}
extern "C" void concept_reset_fast(){for(auto &s:csyn){s.r=1;s.u=0;s.elig=0;s.last=t;}}
// Match local current contacts to the actual measured presynaptic spike pattern.
// Novel patterns may recruit an unused unit; otherwise nearest local overlap
// wins (engineered competition). Only one target's topology is adapted per event.
extern "C" int concept_learn(float novelty,int replacements){
 if(!csn||novelty<0||novelty>1||replacements<1||replacements>cfan)return -2;
 std::vector<int> active;for(int p:csrc)if(cell[p].spikes>0)active.push_back(p);if((int)active.size()<cfan)return -1;
 int best=-1,unused=-1;float maxscore=-1;
 for(int j=0;j<ctn;j++){if(!cuses[j]){if(unused<0)unused=j;continue;}int a=0;for(int k=0;k<cfan;k++)a+=cell[csyn[j*cfan+k].pre].spikes>0;float score=float(a)/cfan;
  if(score>maxscore){maxscore=score;best=j;}}
 if(best<0||(maxscore<novelty&&unused>=0))best=unused;if(best<0)return -2;
 int budget=cuses[best]?replacements:cfan;std::vector<uint8_t> occupied(N,0);for(int k=0;k<cfan;k++)occupied[csyn[best*cfan+k].pre]=1;
 for(int k=0;k<cfan&&budget;k++){auto &s=csyn[best*cfan+k];if(cell[s.pre].spikes>0&&cuses[best])continue;int p=-1;for(int tries=0;tries<(int)active.size()*2;tries++){int q=active[crand()%active.size()];if(!occupied[q]){p=q;break;}}if(p<0)break;
  occupied[s.pre]=0;occupied[p]=1;s.pre=p;s.r=1;s.u=0;s.elig=0;s.last=t;crewired++;budget--;}
 cuses[best]++;clearned++;return best;
}
extern "C" void concept_set_gain(float gain){for(auto &s:csyn)s.w=cl(gain,0,3);}
extern "C" void concept_stats(uint64_t* a){a[0]=clearned;a[1]=crewired;a[2]=std::count_if(cuses.begin(),cuses.end(),[](int x){return x>0;});}
extern "C" void concept_export(int* pre,float* w,int* use){for(size_t k=0;k<csyn.size();k++){pre[k]=csyn[k].pre;w[k]=csyn[k].w;}std::copy(cuses.begin(),cuses.end(),use);}
extern "C" int concept_import(const int* pre,const float* w,const int* use){if(!csn)return -1;for(int j=0;j<ctn;j++){if(use[j]<0)return -2;std::vector<int> seen;for(int k=0;k<cfan;k++){int z=j*cfan+k;int p=pre[z];if(!std::binary_search(csrc.begin(),csrc.end(),p)||!std::isfinite(w[z])||w[z]<0||w[z]>3||std::find(seen.begin(),seen.end(),p)!=seen.end())return -2;seen.push_back(p);}}for(size_t z=0;z<csyn.size();z++){csyn[z].pre=pre[z];csyn[z].w=w[z];}std::copy(use,use+ctn,cuses.begin());concept_reset_fast();return 0;}

// V26 experiment: multimodal, signed, locally learned projections and physical
// lateral inhibition between word ensembles. Word/role allocation is engineered;
// teacher speech and scene are environment data. No classifier in receive().
namespace {
struct LexEdge {Syn s; int feature,sign,mode,group;};
int lv=0,la=0,lg=0,lw=0,li=0;bool lon=false,lateral=true,recall_mem=false;
std::vector<int> lve,lvi,lae,lai,le,lin,lrole;
std::vector<std::vector<LexEdge>> ledges;
std::vector<float> marg26,joint26,ymarg26,pair26;int n26[2]={0,0};
std::vector<float> ordsum26,ordn26;std::vector<int> lfirst;
uint32_t lstart=0;
std::vector<int> bind_ids;std::vector<float> bind_joint,bind_x,bind_y;int bind_n=0;
void lex_clear(){bind_ids.clear();bind_joint.clear();bind_x.clear();bind_y.clear();bind_n=0;lv=la=lg=lw=li=0;lon=false;lateral=true;recall_mem=false;lve.clear();lvi.clear();lae.clear();lai.clear();le.clear();lin.clear();lrole.clear();ledges.clear();marg26.clear();joint26.clear();ymarg26.clear();pair26.clear();ordsum26.clear();ordn26.clear();lfirst.clear();n26[0]=n26[1]=0;}
// Optional fast lexical synapse kinetics. Prior V21–V25 contacts unchanged.
// These time constants are hypotheses, not calibrated human tissue parameters.
bool lexical_fast=false;float lex_tau_r=40.f,lex_tau_u=15.f,lex_nmda=.05f,lex_gabab=.0f,lex_scale=1.f;
void lex_fast_event(Syn &s,Cell &b,int i){
 if(!hist[((t+Q-s.d)%Q)*N+s.pre])return;arrivals[i]++;float elapsed=float(t-s.last)*DT;float U=s.exc?.25f:.42f;
 if(chem_on){s.r=1-(1-s.r)*expf(-elapsed/lex_tau_r);s.u=s.u*expf(-elapsed/lex_tau_u);s.u+=U*(1-s.u);}else{s.r=1;s.u=U;}
 float amp=cl(s.u*(chem_on?(bio36?b.mod.release:zone[b.zone].release):1.f),0,.98f)*s.r;s.r-=amp;s.last=t;relsum[i]+=amp;releases[i]+=amp>0;float w=s.w*amp*lex_scale;auto &a=b.c[s.comp];
 if(s.exc){a.s[0]+=w;a.s[1]+=lex_nmda*w;a.s[2]+=.05f*w;}else{a.s[3]+=w;a.s[4]+=lex_gabab*w;}
}
void lex_receive(int i,Cell& b){if(!lon||ledges.empty())return;for(auto &z:ledges[i]){
 if((z.mode==2||z.mode==3||z.mode==7||z.mode==8||z.mode==10)&&!lateral)continue;if(z.mode==4&&!recall_mem)continue;if(z.s.w>0){if(lexical_fast)lex_fast_event(z.s,b,i);else receive(z.s,b,i,hist.data(),false);}
}}
void lex_add(int dst,int src,int feature,int sign,int mode,int group,float weight,int delay){LexEdge z{};make_syn(z.s,src,dst,feature,false);z.s.comp=0;z.s.d=delay;z.s.exc=sign>0;z.s.w=weight;z.feature=feature;z.sign=sign;z.mode=mode;z.group=group;ledges[dst].push_back(z);}
}
extern "C" int lex_init(int vis,int aud,int groups,int width,int inhibitory,const int* roles){
 lex_clear();if(vis<1||aud<1||groups<2||width<4||width>32||inhibitory<1||inhibitory>8||vis*5+5>=H||aud*5+groups*50+100>=H)return -1;
 lv=vis;la=aud;lg=groups;lw=width;li=inhibitory;lrole.assign(roles,roles+lg);ledges.resize(N);lve.resize(lv);lvi.resize(lv);lae.resize(la);lai.resize(la);le.resize(lg*lw);lin.resize(lg*li);
 for(int j=0;j<lv;j++){lve[j]=5*j+1;lvi[j]=5*j;}
 for(int j=0;j<la;j++){lae[j]=H+5*j+1;lai[j]=H+5*j;}
 int start=H+((la*5+99)/100)*100;
 for(int g=0;g<lg;g++){for(int k=0;k<lw;k++)le[g*lw+k]=start+g*50+5*(k/4)+1+k%4;for(int k=0;k<li;k++)lin[g*li+k]=start+g*50+5*k;}
 for(int g=0;g<lg;g++)for(int j=0;j<lw;j++){
  int dst=le[g*lw+j];for(int k=0;k<lv;k++){lex_add(dst,lve[k],k,1,0,g,0,1);lex_add(dst,lvi[k],k,-1,0,g,0,1);}
  for(int k=0;k<la;k++){lex_add(dst,lae[k],k,1,1,g,0,1);lex_add(dst,lai[k],k,-1,1,g,0,1);}
  for(int h=0;h<lg;h++)if(h!=g&&lrole[h]==lrole[g])for(int k=0;k<li;k++)lex_add(dst,lin[h*li+k],k,-1,3,g,.8f,1);
  for(int k=0;k<lw;k++)if(k!=j)lex_add(dst,le[g*lw+k],k,1,4,g,.015f,2);
  if(lg==24&&g<18)for(int h=18;h<24;h++)for(int k=0;k<lw;k++)lex_add(dst,le[h*lw+k],h,1,5,g,0,2);
 }
 for(int g=0;g<lg;g++)for(int j=0;j<li;j++)for(int k=0;k<lw;k++)lex_add(lin[g*li+j],le[g*lw+k],k,1,2,g,1.f,1);
 marg26.assign(lv+la,0);joint26.assign((size_t)lg*(lv+la),0);ymarg26.assign(2*lg,0);pair26.assign(lg*lg,0);ordsum26.assign(lg,0);ordn26.assign(lg,0);lfirst.assign(lg,-1);return 0;
}
extern "C" void lex_indices(int* a,int* b,int* c,int* d,int* e,int* f){std::copy(lve.begin(),lve.end(),a);std::copy(lvi.begin(),lvi.end(),b);std::copy(lae.begin(),lae.end(),c);std::copy(lai.begin(),lai.end(),d);std::copy(le.begin(),le.end(),e);std::copy(lin.begin(),lin.end(),f);}
extern "C" void lex_enable(int enabled,int inhib,int memory){lon=enabled!=0;lateral=inhib!=0;recall_mem=memory!=0;}
extern "C" void lex_reset(){for(auto &row:ledges)for(auto &z:row){z.s.r=1;z.s.u=0;z.s.elig=0;z.s.last=t;}lstart=t;std::fill(lfirst.begin(),lfirst.end(),-1);}
// Actual teacher spike activity, not target labels, drives covariance statistics.
extern "C" void lex_observe(int mode){if(mode<0||mode>1||!lg)return;int d=mode?la:lv,off=mode?lv:0;const auto& ids=mode?lae:lve;int D=lv+la;for(int k=0;k<d;k++)marg26[off+k]+=std::min(1.f,cell[ids[k]].spikes);
 for(int g=0;g<lg;g++){float y=0;for(int k=0;k<lw;k++)y+=std::min(1.f,cell[le[g*lw+k]].spikes);y/=lw;ymarg26[mode*lg+g]+=y;for(int k=0;k<d;k++)joint26[g*D+off+k]+=y*std::min(1.f,cell[ids[k]].spikes);}if(!mode){for(int g=0;g<lg;g++){float y=0;for(int k=0;k<lw;k++)y+=std::min(1.f,cell[le[g*lw+k]].spikes);y/=lw;for(int h=0;h<lg;h++){float x=0;for(int k=0;k<lw;k++)x+=std::min(1.f,cell[le[h*lw+k]].spikes);pair26[g*lg+h]+=y*x/lw;}}}n26[mode]++;
}
extern "C" void lex_observe_order(int ordinal){for(int g=0;g<lg;g++){float y=0;for(int k=0;k<lw;k++)y+=std::min(1.f,cell[le[g*lw+k]].spikes);if(y>0){ordsum26[g]+=ordinal*y;ordn26[g]+=y;}}}
// Local conditional difference with normalisation per postsynaptic population.
// Sign is represented by distinct excitatory and inhibitory presynaptic cells.
extern "C" int lex_consolidate(float visgain,float audgain,float neg,float inh,float rec,int use_order){
 if(!n26[0]||!n26[1])return -1;int D=lv+la;std::vector<float> score(lg*D),norm(lg*2,0);
 for(int mode=0;mode<2;mode++){int d=mode?la:lv,off=mode?lv:0;float n=n26[mode];for(int g=0;g<lg;g++){float ny=ymarg26[mode*lg+g];for(int k=0;k<d;k++){float j=joint26[g*D+off+k],m=marg26[off+k];float delta=ny>0&&ny<n?j/ny-(m-j)/(n-ny):0;score[g*D+off+k]=delta;norm[g*2+mode]+=std::max(0.f,delta);}}}
 for(auto &row:ledges)for(auto &z:row){if(z.mode<2){int off=z.mode?lv:0;float v=score[z.group*D+off+z.feature],gain=z.mode?audgain:visgain;z.s.w=cl(gain*std::max(0.f,z.sign*v)*(z.sign<0?neg:1)/std::max(1.f,norm[2*z.group+z.mode]),0.f,3.f);if(!z.mode)z.s.d=use_order&&ordn26[z.group]>0?uint8_t(std::clamp(int(1+10*ordsum26[z.group]/ordn26[z.group]+.5f),1,Q-1)):1;else z.s.d=1;}else if(z.mode==3)z.s.w=cl(inh,0.f,3.f);else if(z.mode==4)z.s.w=cl(rec,0.f,3.f);}
 return 0;
}
// Called after the OpenMP membrane update, records onset of each ensemble without
// influencing any neural state or future computation.
void lex_monitor(){if(!lon)return;for(int g=0;g<lg;g++)if(lfirst[g]<0){int sp=0;for(int k=0;k<lw;k++)sp+=hist[(t%Q)*N+le[g*lw+k]];if(sp>0)lfirst[g]=int(t-lstart);}}
extern "C" void lex_first(int* a){std::copy(lfirst.begin(),lfirst.end(),a);}
extern "C" int lex_size(){size_t n=0;for(auto &row:ledges)n+=row.size();return int(n);}
extern "C" void lex_weights(float* w,int load){for(auto &row:ledges)for(auto &z:row){if(load)z.s.w=*w;else *w=z.s.w;w++;}}
extern "C" void lex_delays(uint8_t* d,int load){for(auto &row:ledges)for(auto &z:row){if(load)z.s.d=*d;else *d=z.s.d;d++;}}
// V26 hierarchical binding: latent noun ensembles are trained on shape only;
// color and motion are separate sensory modalities. Links from latent concepts
// to inflected words are learned from physical coactivation. Lexical roles and
// feature segregation are engineering priors, not learned grammar.
extern "C" int lex_hier_consolidate(float ngain,float neg,float fgain,float bgain,float again,float inh,float rec,int order){
 if(lg!=24||lv!=176||!n26[0]||!n26[1])return -1;
 int D=lv+la;std::vector<float> score(lg*D,0),norm(2*lg,0);
 for(int g=0;g<lg;g++)for(int mode=0;mode<2;mode++){
  int d=mode?la:lv,off=mode?lv:0;float n=n26[mode],ny=ymarg26[mode*lg+g];
  for(int k=0;k<d;k++){
   if(!mode&&((g>=18&&k>=128)||(g<6&&(k<128||k>=152))||(g>=6&&g<12)||(g>=12&&g<18&&k<152)))continue;
   float j=joint26[g*D+off+k],m=marg26[off+k],delta=ny>0&&ny<n?j/ny-(m-j)/(n-ny):0;
   score[g*D+off+k]=delta;norm[2*g+mode]+=std::max(0.f,delta);
  }
 }
 for(auto &row:ledges)for(auto &z:row){
  int g=z.group;
  if(z.mode<2){float x=score[g*D+(z.mode?lv:0)+z.feature];float gain=z.mode?again:(g>=18?ngain:fgain);z.s.w=cl(gain*std::max(0.f,z.sign*x)*(z.sign<0?neg:1.f)/std::max(1.f,norm[2*g+z.mode]),0.f,3.f);
   z.s.d=z.mode?1:(g>=18?1:9);
  }else if(z.mode==3)z.s.w=cl(inh,0.f,3.f);else if(z.mode==4)z.s.w=cl(rec,0.f,3.f);
  else if(z.mode==5){int h=z.feature;float both=pair26[g*lg+h];z.s.w=both>0?cl((g>=6&&g<12?2*bgain:bgain)/lw,0.f,3.f):0;z.s.d=order&&ordn26[g]>0?uint8_t(std::clamp(int(1+10*ordsum26[g]/ordn26[g]+.5f),1,Q-1)):1;}
 }
 return 0;
}
// Feedforward inhibitory competition: interneurons receive the same learned
// evidence early. Their spikes suppress competing excitatory AND inhibitory
// ensembles. No software chooses a winner. The lead time/gain are calibrated.
extern "C" int lex_fast_compete(float igain,float strength,int lag){
 if(lg!=24||igain<0||strength<0||lag<0||lag>=Q)return -1;
 for(auto &row:ledges)row.erase(std::remove_if(row.begin(),row.end(),[](const LexEdge& z){return z.mode==7||z.mode==8;}),row.end());
 for(int g=0;g<lg;g++){
  auto sample=ledges[le[g*lw]];
  for(int j=0;j<li;j++){
   int dst=lin[g*li+j];
   for(auto z:sample)if(z.mode<2||z.mode==5){z.mode=7;z.s.w=cl(z.s.w*igain,0.f,3.f);z.s.d=1;z.s.last=t;z.s.r=1;z.s.u=z.s.elig=0;ledges[dst].push_back(z);}
   for(int h=0;h<lg;h++)if(h!=g&&lrole[h]==lrole[g])for(int k=0;k<li;k++)lex_add(dst,lin[h*li+k],k,-1,8,g,cl(strength,0.f,3.f),1);
  }
  for(int j=0;j<lw;j++)for(auto &z:ledges[le[g*lw+j]])if(z.mode<2||z.mode==5)z.s.d=uint8_t(std::min(Q-1,int(z.s.d)+lag));
 }
 return 0;
}
// Monitor-only window boundary: preserves membrane, chemistry, delayed spikes,
// synaptic resources and all learned state between developmental events.
extern "C" void lex_window(){lstart=t;std::fill(lfirst.begin(),lfirst.end(),-1);}
extern "C" int lex_stat_size(){return int(marg26.size()+joint26.size()+ymarg26.size()+pair26.size()+ordsum26.size()+ordn26.size()+2);}
extern "C" int lex_stats(float* a,int load){
 if(!lg)return -1;float *p=a;for(auto q:{&marg26,&joint26,&ymarg26,&pair26,&ordsum26,&ordn26}){if(load){for(size_t k=0;k<q->size();k++)if(!std::isfinite(p[k])||p[k]<0)return -2;std::copy(p,p+q->size(),q->begin());p+=q->size();}else p=std::copy(q->begin(),q->end(),p);}
 if(load){if(p[0]<0||p[1]<0||!std::isfinite(p[0])||!std::isfinite(p[1])||p[0]>1e8||p[1]>1e8)return -2;n26[0]=int(p[0]);n26[1]=int(p[1]);}else{p[0]=n26[0];p[1]=n26[1];}return 0;
}
// Revise the visual noun motor association, from an actual clamped latent +
// teacher event. Never consult the noun identity during synaptic update.
extern "C" int lex_revise_noun(float rate,float strength){
 if(lg!=24||rate<0||rate>1||strength<0||strength>3)return -1;int changed=0;
 for(auto &row:ledges)for(auto &z:row)if((z.mode==5||z.mode==7)&&z.group>=6&&z.group<12&&std::find(le.begin()+18*lw,le.end(),int(z.s.pre))!=le.end()){
  float x=std::min(1.f,cell[z.s.pre].spikes),y=0;for(int k=0;k<lw;k++)y+=std::min(1.f,cell[le[z.group*lw+k]].spikes);y/=lw;
  float old=z.s.w;z.s.w=cl(old+rate*x*(strength*y/lw-old),0.f,3.f);changed+=old!=z.s.w;
 }return changed;
}
// New anatomical projection from a reasoning bank into latent noun ensembles.
// Source IDs are an anatomical interface. Paired spike activity, not a lookup
// table, establishes associations. Only the first reasoning cue is stimulated
// in a subsequent chained recall.
extern "C" int lex_bind_init(int ns,const int* ids){
 if(lg!=24||ns<1||ns>4096)return -1;for(int k=0;k<ns;k++)if(ids[k]<0||ids[k]>=N||ids[k]%5==0)return -2;
 bind_ids.assign(ids,ids+ns);bind_joint.assign(6*ns,0);bind_x.assign(ns,0);bind_y.assign(6,0);bind_n=0;
 for(auto &row:ledges)row.erase(std::remove_if(row.begin(),row.end(),[](const LexEdge& z){return z.mode==9||z.mode==10;}),row.end());
 for(int g=18;g<24;g++){for(int j=0;j<lw;j++)for(int k=0;k<ns;k++)lex_add(le[g*lw+j],ids[k],k,1,9,g,0,5);for(int j=0;j<li;j++)for(int k=0;k<ns;k++)lex_add(lin[g*li+j],ids[k],k,1,10,g,0,1);}
 return 0;
}
extern "C" void lex_bind_observe(){if(bind_ids.empty())return;int ns=bind_ids.size();for(int k=0;k<ns;k++)bind_x[k]+=std::min(1.f,cell[bind_ids[k]].spikes);for(int g=0;g<6;g++){float y=0;for(int j=0;j<lw;j++)y+=std::min(1.f,cell[le[(18+g)*lw+j]].spikes);y/=lw;bind_y[g]+=y;for(int k=0;k<ns;k++)bind_joint[g*ns+k]+=y*std::min(1.f,cell[bind_ids[k]].spikes);}bind_n++;}
extern "C" int lex_bind_consolidate(float gain){if(!bind_n)return -1;int ns=bind_ids.size();std::vector<float> val(6*ns),norm(6,0);for(int g=0;g<6;g++)for(int k=0;k<ns;k++){float j=bind_joint[g*ns+k],x=bind_x[k],y=bind_y[g];float w=std::max(0.f,j/bind_n-x*y/(bind_n*bind_n));val[g*ns+k]=w;norm[g]+=w;}for(auto &row:ledges)for(auto &z:row)if(z.mode==9||z.mode==10)z.s.w=cl(gain*val[(z.group-18)*ns+z.feature]/std::max(.001f,norm[z.group-18]),0.f,3.f);return 0;}
extern "C" void lex_bind_enable(int enable){/* Retain prior weights; caller can use saved full weights for ablations. */if(!enable)for(auto &row:ledges)for(auto &z:row)if(z.mode==9||z.mode==10)z.s.w=0;}
namespace {struct LexHeader{uint64_t magic;uint32_t cells,topology,time,vis,aud,groups,width,inhib,enabled,lateral_on,mem,start,nvis,naud;};}
extern "C" int lex_save(const char* path){
 if(!lg)return -1;FILE* f=fopen(path,"wb");if(!f)return -1;LexHeader h{};h.magic=0x42494f32364c4558ULL;h.cells=N;h.topology=seed;h.time=t;h.vis=lv;h.aud=la;h.groups=lg;h.width=lw;h.inhib=li;h.enabled=lon;h.lateral_on=lateral;h.mem=recall_mem;h.start=lstart;h.nvis=n26[0];h.naud=n26[1];
 bool ok=fwrite(&h,sizeof(h),1,f)==1;auto wr=[&](const auto& a){uint64_t n=a.size();return fwrite(&n,sizeof(n),1,f)==1&&(n==0||fwrite(a.data(),sizeof(a[0]),n,f)==n);};
 for(auto &row:ledges)if(!row.empty()){int i=&row-&ledges[0];ok=ok&&fwrite(&i,sizeof(i),1,f)==1&&wr(row);}int end=-1;ok=ok&&fwrite(&end,sizeof(end),1,f)==1&&wr(lrole)&&wr(lfirst)&&wr(marg26)&&wr(joint26)&&wr(ymarg26)&&wr(pair26)&&wr(ordsum26)&&wr(ordn26)&&wr(bind_ids)&&wr(bind_joint)&&wr(bind_x)&&wr(bind_y)&&fwrite(&bind_n,sizeof(bind_n),1,f)==1;if(fclose(f))ok=false;return ok?0:-2;
}
// Exact matching topology must be constructed before load. Validates size and
// fixed presynaptic identifiers, polarity, and compartment for every contact.
extern "C" int lex_load(const char* path){
 if(!lg)return -1;FILE* f=fopen(path,"rb");if(!f)return -1;LexHeader h{};bool ok=fread(&h,sizeof(h),1,f)==1&&h.magic==0x42494f32364c4558ULL&&h.cells==(uint32_t)N&&h.topology==(uint32_t)seed&&h.time==t&&h.vis==(uint32_t)lv&&h.aud==(uint32_t)la&&h.groups==(uint32_t)lg&&h.width==(uint32_t)lw&&h.inhib==(uint32_t)li&&h.enabled<=1&&h.lateral_on<=1&&h.mem<=1&&h.start<=t;
 auto rd=[&](auto& a){uint64_t n=0;return fread(&n,sizeof(n),1,f)==1&&n==a.size()&&(n==0||fread(a.data(),sizeof(a[0]),n,f)==n);};auto edges=ledges;int ix=0;std::vector<uint8_t> seen(N,0);
 while(ok){ok=fread(&ix,sizeof(ix),1,f)==1;if(!ok||ix==-1)break;if(ix<0||ix>=N||seen[ix]||edges[ix].empty()){ok=false;break;}seen[ix]=1;ok=rd(edges[ix]);}
 if(ok)for(int i=0;i<N;i++)if(!edges[i].empty()&&!seen[i])ok=false;
 auto roles=lrole,first=lfirst,bids=bind_ids;auto m=marg26,j=joint26,y=ymarg26,p=pair26,o=ordsum26,on=ordn26,bj=bind_joint,bx=bind_x,by=bind_y;int bn=0;
 ok=ok&&rd(roles)&&roles==lrole&&rd(first)&&rd(m)&&rd(j)&&rd(y)&&rd(p)&&rd(o)&&rd(on)&&rd(bids)&&bids==bind_ids&&rd(bj)&&rd(bx)&&rd(by)&&fread(&bn,sizeof(bn),1,f)==1&&bn>=0&&fgetc(f)==EOF;fclose(f);if(!ok)return -2;
 for(int i=0;i<N;i++)for(size_t k=0;k<edges[i].size();k++){auto &a=edges[i][k];auto &b=ledges[i][k];if(a.s.pre!=b.s.pre||a.s.exc!=b.s.exc||a.s.comp!=b.s.comp||a.feature!=b.feature||a.mode!=b.mode||a.group!=b.group||a.sign!=b.sign||!a.s.d||a.s.d>=Q||a.s.last>t||!std::isfinite(a.s.w)||a.s.w<0||a.s.w>3||!std::isfinite(a.s.r)||a.s.r<0||a.s.r>1||!std::isfinite(a.s.u)||a.s.u<0||a.s.u>1||!std::isfinite(a.s.elig))return -3;}
 for(auto q:{&m,&j,&y,&p,&o,&on,&bj,&bx,&by})for(float x:*q)if(!std::isfinite(x)||x<0)return -3;
 ledges.swap(edges);lfirst.swap(first);marg26.swap(m);joint26.swap(j);ymarg26.swap(y);pair26.swap(p);ordsum26.swap(o);ordn26.swap(on);bind_joint.swap(bj);bind_x.swap(bx);bind_y.swap(by);bind_n=bn;n26[0]=h.nvis;n26[1]=h.naud;lstart=h.start;lon=h.enabled;lateral=h.lateral_on;recall_mem=h.mem;return 0;
}

// V27 experimental graph. Group allocation and task feature banks are engineered.
// Physical E/I contacts are grown from teacher spike coactivity, not answer tables.
namespace {
constexpr int W27=16,I27=4,S27=20;
struct F27Link {std::vector<int> src,dst;std::vector<float> x,y,xy,trace30;bool pending30=false;int n=0,delay=1;};
struct F27Edge {Syn s;int link;};
int fgroups=0,foffset=0;bool fon=false;std::vector<uint8_t> fen;std::vector<F27Link> flinks;std::vector<std::vector<F27Edge>> fedges;
int fe(int g,int k){return foffset+g*S27+5*(k/4)+1+k%4;}
int fi(int g,int k){return foffset+g*S27+5*k;}

// V29-R: separate somatic receptor state for F27 graph only.
// Parent Comp/Syn ABI and conductances are unchanged. Parameters are engineering
// hypotheses, not fitted human receptor kinetics. 5 states share soma voltage.
std::vector<std::array<float,5>> rec29;
bool rec29_on=false;
std::array<float,5> rec29_decay={.967216f,.998668f,.991701f,.987578f,.999334f};
float rec29_tr=30,rec29_tu=15,rec29_nmda=.05f,rec29_gabab=0,rec29_scale=1.3f;
void rec29_clear(){rec29.clear();rec29_on=false;}
void rec29_reset(){for(auto &a:rec29)a.fill(0);}
void rec29_event(Syn &s,Cell &b,int i){
 if(!hist[((t+Q-s.d)%Q)*N+s.pre])return;
 arrivals[i]++;float elapsed=float(t-s.last)*DT,U=s.exc?.25f:.42f;
 if(chem_on){s.r=1-(1-s.r)*expf(-elapsed/rec29_tr);s.u=s.u*expf(-elapsed/rec29_tu);s.u+=U*(1-s.u);}else{s.r=1;s.u=U;}
 float amp=cl(s.u*(chem_on?(bio36?b.mod.release:zone[b.zone].release):1.f),0,.98f)*s.r;s.r-=amp;s.last=t;relsum[i]+=amp;releases[i]+=amp>0;
 float w=s.w*amp*rec29_scale;auto &a=rec29[i];
 if(s.exc){a[0]+=w;a[1]+=rec29_nmda*w;a[2]+=.05f*w;}else{a[3]+=w;a[4]+=rec29_gabab*w;}
}
void rec29_step(int i){if(rec29_on)for(int k=0;k<5;k++)rec29[i][k]*=rec29_decay[k];}
float rec29_g(int i,int c,int k){return rec29_on&&c==0?rec29[i][k]:0.f;}

void f27_clear(){auto_link36=-1;rec29_clear();fgroups=foffset=0;fon=false;fen.clear();flinks.clear();fedges.clear();}
float f27_act(int g){float a=0;for(int k=0;k<W27;k++)a+=cell[fe(g,k)].spikes>0;return a/W27;}
void auto36_event(Syn &s,Cell& b,int i){if(!hist[((t+Q-s.d)%Q)*N+s.pre])return;arrivals[i]++;float elapsed=float(t-s.last)*DT,U=.42f;if(chem_on){s.r=1-(1-s.r)*expf(-elapsed/lex_tau_r);s.u=s.u*expf(-elapsed/lex_tau_u);s.u+=U*(1-s.u);}else{s.r=1;s.u=U;}float amp=cl(s.u*(chem_on?(bio36?b.mod.release:zone[b.zone].release):1.f),0,.98f)*s.r;s.r-=amp;s.last=t;relsum[i]+=amp;releases[i]+=amp>0;b.auto_gaba+=s.w*amp*lex_scale;}
void f27_receive(int i,Cell& b){if(!fon||fedges.empty())return;for(auto &z:fedges[i])if(fen[z.link]&&z.s.w>0){if(z.link==auto_link36&&!z.s.exc)auto36_event(z.s,b,i);else if(rec29_on)rec29_event(z.s,b,i);else lex_fast_event(z.s,b,i);}}
void f27_add(int l,int dst,int src,bool ex,float w,int delay){F27Edge z{};make_syn(z.s,src,dst,l,false);z.s.comp=0;z.s.exc=ex;z.s.w=w;z.s.d=std::clamp(delay,1,Q-1);z.s.last=t;z.link=l;fedges[dst].push_back(z);}
}
extern "C" int f27_init(int groups,int offset){f27_clear();if(groups<2||offset<0||offset%5||((long long)offset+groups*S27)>N)return -1;fgroups=groups;foffset=offset;fedges.resize(N);return 0;}
extern "C" int f27_link(int ns,const int* src,int nd,const int* dst,int delay){if(!fgroups||ns<1||nd<1||delay<1||delay>=Q)return -1;F27Link p;p.src.assign(src,src+ns);p.dst.assign(dst,dst+nd);for(int g:p.src)if(g<0||g>=fgroups)return -1;for(int g:p.dst)if(g<0||g>=fgroups)return -1;p.x.assign(ns,0);p.y.assign(nd,0);p.xy.assign((size_t)ns*nd,0);p.delay=delay;flinks.push_back(std::move(p));fen.push_back(1);return (int)flinks.size()-1;}
extern "C" int mark_auto36(int link,float tau){if(link<0||link>=(int)flinks.size()||!std::isfinite(tau)||tau<=0)return -1;auto_link36=link;auto_decay36=expf(-DT/tau);return 0;}
extern "C" void f27_enable(int on){fon=on!=0;}
extern "C" void f27_link_enable(int l,int on){if(l>=0&&l<(int)fen.size())fen[l]=on!=0;}
extern "C" void f27_indices(int* e,int* i){for(int g=0;g<fgroups;g++){for(int k=0;k<W27;k++)e[g*W27+k]=fe(g,k);for(int k=0;k<I27;k++)i[g*I27+k]=fi(g,k);}}
extern "C" int f27_observe(int l){if(l<0||l>=(int)flinks.size())return -1;auto &p=flinks[l];std::vector<float> a(p.src.size()),b(p.dst.size());for(size_t k=0;k<a.size();k++){a[k]=f27_act(p.src[k]);p.x[k]+=a[k];}for(size_t j=0;j<b.size();j++){b[j]=f27_act(p.dst[j]);p.y[j]+=b[j];for(size_t k=0;k<a.size();k++)p.xy[j*a.size()+k]+=b[j]*a[k];}p.n++;return 0;}
// mode 0: local conditional difference, opposing input evidence inhibits.
// mode 1: directed conditional association P(post spike | pre spike).
// These are learned conditional conductances, not a globally optimized decoder.
extern "C" int f27_consolidate(int l,float gain,float inhib,int mode){if(l<0||l>=(int)flinks.size()||gain<0||inhib<0||mode<0||mode>2)return -1;auto &p=flinks[l];if(!p.n)return -2;for(auto &row:fedges)row.erase(std::remove_if(row.begin(),row.end(),[l](const F27Edge& z){return z.link==l;}),row.end());for(size_t j=0;j<p.dst.size();j++)for(size_t k=0;k<p.src.size();k++){float xy=p.xy[j*p.src.size()+k],x=p.x[k],y=p.y[j],v=0;if(mode==0)v=(y>0&&y<p.n)?xy/y-(x-xy)/(p.n-y):0;else v=x>0?xy/x:0;if(mode==1&&v<.75f)continue;if(std::abs(v)<.02f)continue;bool ex=v>0;int ns=ex?W27:I27;float w=std::clamp(std::abs(v)*(ex?gain:inhib)/ns,0.f,3.f);for(int z=0;z<W27;z++)for(int u=0;u<ns;u++)f27_add(l,fe(p.dst[j],z),ex?fe(p.src[k],u):fi(p.src[k],u),ex,w,ex?p.delay:1);}return 0;}
extern "C" void f27_reset(){for(auto &row:fedges)for(auto &z:row){z.s.r=1;z.s.u=0;z.s.elig=0;z.s.last=t;}}
extern "C" int f27_contacts(){size_t n=0;for(auto &row:fedges)n+=row.size();return (int)n;}
// Returns contact records for audit, including both learned and structural state.
extern "C" void f27_export(int* p,float* w){for(int i=0;i<N;i++)for(auto &z:fedges[i]){*p++=i;*p++=z.s.pre;*p++=z.link;*p++=z.s.d;*p++=z.s.exc;*w++=z.s.w;}}

// V27 unsupervised multimodal assembly pilot. Physical feedforward/lateral
// inhibition; no software argmax or class label in the local learning rule.
namespace {
struct U27Edge{Syn s;};int ud=0,uv=0,ug=0,ustart=0;bool uon=false;float ugain=0,uinh=0;
std::vector<float> uw,urate;std::vector<int> us,ue,ui;std::vector<std::vector<U27Edge>> ued;uint64_t updates27=0,rewires27=0;
void u27_clear(){ud=uv=ug=ustart=0;uon=false;uw.clear();urate.clear();us.clear();ue.clear();ui.clear();ued.clear();updates27=rewires27=0;}
void u27_receive(int i,Cell& b){if(!uon||ued.empty())return;for(auto &z:ued[i])lex_fast_event(z.s,b,i);}
void u27_add(int dst,int src,bool exc,float w,int delay){if(w<=0)return;U27Edge z{};make_syn(z.s,src,dst,src,false);z.s.comp=0;z.s.exc=exc;z.s.w=std::clamp(w,0.f,3.f);z.s.d=delay;z.s.last=t;ued[dst].push_back(z);}
void u27_build(){for(auto &row:ued)row.clear();for(int g=0;g<ug;g++){
 for(int j=0;j<16;j++)for(int k=0;k<ud;k++)if(uw[g*ud+k]>0)u27_add(ue[g*16+j],us[k],true,ugain*uw[g*ud+k],5);
 for(int j=0;j<4;j++)for(int k=0;k<ud;k++)if(uw[g*ud+k]>0)u27_add(ui[g*4+j],us[k],true,ugain*uw[g*ud+k],1);
 for(int h=0;h<ug;h++)if(h!=g)for(int k=0;k<4;k++){for(int j=0;j<16;j++)u27_add(ue[g*16+j],ui[h*4+k],false,uinh,1);for(int j=0;j<4;j++)u27_add(ui[g*4+j],ui[h*4+k],false,uinh,1);}
 }}
void u27_norm(int g,int lo,int hi){float z=0;for(int k=lo;k<hi;k++)z+=uw[g*ud+k];if(z<=0)return;for(int k=lo;k<hi;k++)uw[g*ud+k]/=z;}
}
extern "C" int u27_init(int v,int a,int groups,int rseed,float gain,float inhibition){u27_clear();if(v<8||a<8||groups<2||v+a>1024||gain<=0||inhibition<0)return -1;uv=v;ud=v+a;ug=groups;ustart=((ud*5+19)/20)*20;if(ustart+ug*20>N){u27_clear();return -2;}ugain=gain;uinh=inhibition;uw.assign(ug*ud,0);urate.assign(ug,0);us.resize(ud);ue.resize(ug*16);ui.resize(ug*4);ued.resize(N);for(int k=0;k<ud;k++)us[k]=5*k+1;
 for(int g=0;g<ug;g++){for(int j=0;j<16;j++)ue[g*16+j]=ustart+g*20+5*(j/4)+1+j%4;for(int j=0;j<4;j++)ui[g*4+j]=ustart+g*20+5*j;for(int k=0;k<ud;k++){uint32_t a=mix(uint32_t(rseed)+g*3571u+k*37u);uw[g*ud+k]=(a%100<24)?(.2f+float((a>>9)%100)/100):0;}u27_norm(g,0,uv);u27_norm(g,uv,ud);}u27_build();return 0;}
extern "C" void u27_enable(int yes){uon=yes!=0;}
extern "C" void u27_indices(int* s,int* e,int* i){std::copy(us.begin(),us.end(),s);std::copy(ue.begin(),ue.end(),e);std::copy(ui.begin(),ui.end(),i);}
extern "C" void u27_reset(){for(auto &row:ued)for(auto &z:row){z.s.r=1;z.s.u=0;z.s.elig=0;z.s.last=t;}}
extern "C" void u27_params(float gain,float inhibition){ugain=gain;uinh=inhibition;u27_build();}
// Learn from *every* spiking output population, never select a software winner.
// L1 normalization and pruning are explicit engineering approximations.
extern "C" int u27_learn(float eta,float prune,float home){if(!ug||eta<=0||eta>1||prune<0||home<0)return -1;std::vector<float> x(ud);float vx=0,ax=0;for(int k=0;k<ud;k++){x[k]=cell[us[k]].spikes>0;if(k<uv)vx+=x[k];else ax+=x[k];}int n=0;
 for(int g=0;g<ug;g++){float y=0;for(int j=0;j<16;j++)y+=cell[ue[g*16+j]].spikes>0;y/=16;urate[g]=.99f*urate[g]+.01f*y;if(home>0)for(int j=0;j<16;j++)cell[ue[g*16+j]].home=std::clamp(cell[ue[g*16+j]].home+home*(1.f/ug-urate[g]),-3.f,3.f);if(y==0)continue;n++;updates27++;
  for(int k=0;k<ud;k++){float den=k<uv?vx:ax;if(den==0)continue;float old=uw[g*ud+k],w=(1-eta*y)*old+eta*y*x[k]/den;if(w<prune)w=0;uw[g*ud+k]=w;rewires27+=(old==0)!=(w==0);}u27_norm(g,0,uv);u27_norm(g,uv,ud);
 }if(n)u27_build();return n;}
extern "C" void u27_export(float* w){std::copy(uw.begin(),uw.end(),w);}
extern "C" void u27_counts(uint64_t* p){p[0]=updates27;p[1]=rewires27;p[2]=std::count_if(uw.begin(),uw.end(),[](float x){return x>0;});}

// V31 independently plastic second bank. One new scalar conductance per old
// contact slot (including configured legacy extensions), no copied weights.
// Old contacts are not resized or remapped. New bank is opt-in; frozen old
// learning in capacity tests. Approximate activity-window plasticity.
namespace {
std::vector<Syn> bank31;std::vector<size_t> starts31;bool enabled31=false;uint64_t parent_slots31=0,updates31=0;
void clear31(){index56_ready=false;bank31.clear();starts31.clear();enabled31=false;parent_slots31=updates31=0;}
void recv31(int i,Cell &b){if(!enabled31||starts31.empty())return;for(size_t k=starts31[i];k<starts31[i+1];k++)receive(bank31[k],b,i,hist.data(),false);}
void reset31(){for(auto &s:bank31){s.r=1;s.u=0;s.elig=0;s.last=t;}}
}
extern "C" int init31(float initial){
 if(N<200||!std::isfinite(initial)||initial<0||initial>.1f)return -1;
 clear31();uint64_t extension=chain_syn.size()+msyn.size()+csyn.size();for(auto &r:ledges)extension+=r.size();for(auto &r:fedges)extension+=r.size();
 parent_slots31=loc.size()+br.size()+extension;starts31.resize(N+1,0);
 for(int i=0;i<N;i++)starts31[i+1]=starts31[i]+LR+(i>=H?BR:0)+extension/N+(uint64_t(i)<extension%N);
 if(starts31.back()!=parent_slots31)return -2;bank31.resize(parent_slots31);
 #pragma omp parallel for
 for(int i=0;i<N;i++){
  for(size_t k=starts31[i];k<starts31[i+1];k++){
   unsigned j=unsigned(k-starts31[i]);uint32_t a=mix(uint32_t(i)*12727u+j*91771u+seed*71u+310031u);int offset=(j>=LR&&i>=H)?0:(i/H)*H;int p=offset+int(a%H);if(p==i)p=offset+((p-offset+1)%H);
   // Independently assigned physical contacts; repeated pre/post pairs can
   // represent distinct release sites. Their weights remain independent.
   make_syn(bank31[k],p,i,j+113,false);bank31[k].w=initial;bank31[k].last=t;
  }
 }
 return 0;
}
extern "C" void enable31(int on){enabled31=on!=0;}
extern "C" void counts31(uint64_t *x){x[0]=parent_slots31;x[1]=bank31.size();x[2]=parent_slots31+bank31.size();x[3]=updates31;x[4]=std::count_if(bank31.begin(),bank31.end(),[](const Syn&s){return s.w>0;});}
extern "C" uint64_t learn31(float lr){
 if(bank31.empty()||!std::isfinite(lr)||lr<=0||lr>.1f)return 0;uint64_t changes=0;
 #pragma omp parallel for reduction(+:changes)
 for(int i=0;i<N;i++){
  float y=std::min(1.f,cell[i].spikes);
  for(size_t k=starts31[i];k<starts31[i+1];k++){
   auto &s=bank31[k];float x=std::min(1.f,cell[s.pre].spikes);float old=s.w;
   // Active pre-synaptic cells strengthen/attenuate according to post activity.
   // No labels, outcome IDs or parent weight updates.
   s.w=cl(old+lr*x*(s.exc?(y-.2f):(.2f-y)),0.f,.1f);changes+=s.w!=old;
  }
 }
 updates31+=changes;return changes;
}
extern "C" int weights31(float *p,int load){if(!p||bank31.empty())return -1;if(load){for(size_t k=0;k<bank31.size();k++)if(!std::isfinite(p[k])||p[k]<0||p[k]>.1f)return -2;}for(size_t k=0;k<bank31.size();k++){if(load)bank31[k].w=p[k];else p[k]=bank31[k].w;}return 0;}

namespace {void clear34();}
extern "C" int init(int cells,int topology,int threads){if(cells<100||cells%100||threads<1)return -1;clear37();clear34();clear31();chain_clear();multi_clear();concept_clear();lex_clear();f27_clear();u27_clear();N=cells;H=N/2;Z=N/100;seed=topology;t=0;omp_set_dynamic(0);omp_set_num_threads(threads);tab.resize(2001);for(int i=0;i<=2000;i++){float v=-120+i*.1f;float *g=tab[i].inf,*a=tab[i].a;float inf[G]={sig((v+35)/7.8f),sig(-(v+55)/7),sig((v+35)/10),sig((v+52)/5),sig((v+50)/11),sig(-(v+75)/7),sig((v+35)/10),sig(-(v+82)/7),sig((v+20)/7),sig((v+57)/6),sig(-(v+77)/5)};auto ga=[v](float c,float w){return expf(-sq((v-c)/w));};float ts[G]={.065f+.16f*ga(-40,20),.5f+4.5f*sig(-(v+40)/8),.65f+2.3f*ga(-40,30),.4f+ga(-45,25),.7f+1.3f*ga(-50,22),12+20*ga(-65,20),25+60*ga(-45,25),30+180*ga(-80,30),1.5f+3*ga(-30,20),2+5*ga(-60,25),15+30*ga(-70,25)};for(int k=0;k<G;k++){g[k]=inf[k];a[k]=-expm1f(-DT/ts[k]);}}
decayR.resize(30001);decayU.resize(30001);decayE.resize(30001);for(int i=0;i<30001;i++){decayR[i]=expf(-i*DT/400);decayU[i]=expf(-i*DT/70);decayE[i]=expf(-i*DT/1000);}
cell.resize(N);ionic_limits.assign(N,0);loc.resize((size_t)N*LR);br.resize((size_t)H*BR);zone.resize(Z);hist.assign((size_t)Q*N,0);ever.assign(N,0);arrivals.assign(N,0);releases.assign(N,0);relsum.assign(N,0);bad.assign(N,0);changed.assign(N,0);minv.assign(N,1e6f);maxv.assign(N,-1e6f);
prev_soma.assign(N,-68);prev_pre.assign(N,0);
for(auto &z:zone){for(int k=0;k<F;k++)z.f[k]=base[k];z.ko=3.5f;z.glia=.1f;modulate(z);}
#pragma omp parallel for
for(int i=0;i<N;i++){auto &b=cell[i];b.zone=i/100;uint32_t a=mix(i+seed);b.type=i%5?int(a%4):4+int(a%4);b.gap=-1;if(i%5==0){int x=i/5;b.gap=(x%2?i-5:i+5);if(b.gap<0||b.gap>=N)b.gap=-1;}b.atp=1;b.pre=b.post=b.rate=b.home=b.spikes=b.load=b.kout=0;for(int c=0;c<C;c++)for(int k=0;k<G;k++){float u=(mix(uint32_t(i)*733u+uint32_t(c)*137u+uint32_t(k)*721u+seed*19u)%10001)/10000.f;b.individual[c][k]=dens[c][k]*(.96f+.08f*u);}for(int k=0;k<F;k++)b.affinity[k]=.30f+.10f*(mix(uint32_t(i)*719u+uint32_t(k)*197u+seed*31u)%10001)/10000.f;for(int r=0;r<R36;r++){float u=(mix(uint32_t(i)*917u+uint32_t(r)*463u+seed*61u)%10001)/10000.f;b.expr33[r]=.55f+.7f*u;b.kd33[r]=receptors36[r].kd*(.9f+.2f*u);if(r==10)b.expr33[r]*=b.type==6?1.8f:.25f;if(r==28&&b.type<4)b.expr33[r]*=.15f;}reset_bio36(b);for(auto &c:b.c)reset_comp(c);
for(int k=0;k<LR;k++){uint32_t a=mix(i*137u+k*31u+seed*17u);int start=i/100*100;int p;if(k<12)p=start+5*(a%20)+1+(a%4);else p=start+5*(a%20);if(k%4==0){int oldH=(N>=10000&&i<7000)?3500:((N>10000&&i<10000)?5000:H);int base=(i/oldH)*oldH;p=base+5*(a%(oldH/5))+(k<12?1+a%4:0);}if(p==i)p=start+((p-start+5)%100);make_syn(loc[(size_t)i*LR+k],p,i,k,false);}
if(i>=H)for(int k=0;k<BR;k++){size_t idx=(size_t)(i-H)*BR+k;uint32_t a=mix((uint32_t)idx+seed*137u);int p=5*(a%(H/5))+(k<BR/2?1+(a%4):0);make_syn(br[idx],p,i,k,true);}}
return 0;}
extern "C" void configure36(int enabled,float fast_gaba_ms){bio36=std::clamp(enabled,0,2);gaba36=fast_gaba_ms>0?expf(-DT/fast_gaba_ms):0;}
extern "C" void configure(int bridge,int chemistry){bridge_on=bridge;chem_on=chemistry;}
extern "C" void load_bridge(const float* w){for(size_t i=0;i<br.size();i++)br[i].w=w[i];}
extern "C" void save_bridge(float* w){for(size_t i=0;i<br.size();i++)w[i]=br[i].w;}
extern "C" void learn_bridge(const float *count,float lr){
#pragma omp parallel for
for(int i=H;i<N;i++){float err=std::min(1.f,count[i])-.25f;for(int k=0;k<BR;k++){auto &s=br[(size_t)(i-H)*BR+k];float pre=std::min(1.f,count[s.pre])-.25f;float old=s.w;s.w=cl(old+lr*(s.exc?1.f:-1.f)*err*pre,0.f,1.5f);changed[i]+=s.w!=old;}}}
namespace {
// Indexes only loc/br/bank31 arrivals. Every real receive() remains unchanged.
// Per-cell sort preserves original order: local, bridge, then additional bank.
struct Arr56 {uint32_t dst,ordinal;};
std::vector<size_t> offset56;
std::vector<Arr56> entries56;
std::vector<std::vector<uint32_t>> pending56;
std::vector<uint32_t> touched56;
void build56(){
 const size_t keys=size_t(Q)*N;offset56.assign(keys+1,0);
 auto visit=[&](auto consume){for(int i=0;i<N;i++){
  for(int k=0;k<LR;k++)consume(loc[size_t(i)*LR+k],i,k);
  if(i>=H)for(int k=0;k<BR;k++)consume(br[size_t(i-H)*BR+k],i,LR+k);
  if(!starts31.empty())for(size_t k=starts31[i];k<starts31[i+1];k++)consume(bank31[k],i,LR+BR+uint32_t(k-starts31[i]));
 }};
 visit([&](const Syn& s,int i,uint32_t ord){++offset56[size_t(s.d)*N+s.pre+1];});
 for(size_t k=1;k<offset56.size();k++)offset56[k]+=offset56[k-1];
 entries56.resize(offset56.back());auto cursor=offset56;
 visit([&](const Syn& s,int i,uint32_t ord){entries56[cursor[size_t(s.d)*N+s.pre]++]={uint32_t(i),ord};});
 pending56.clear();pending56.resize(N);touched56.clear();
 for(int slot=0;slot<Q;slot++){auto &v=active57[slot];v.clear();for(int p=0;p<N;p++)if(hist[size_t(slot)*N+p])v.push_back(p);}
 index56_ready=true;
}
void prepare56(){
 if(!index56_ready)build56();
 for(uint32_t i:touched56)pending56[i].clear();touched56.clear();
 for(int d=1;d<Q;d++){
  size_t base=size_t(d)*N;
  for(uint32_t p:active57[(t+Q-d)%Q])for(size_t k=offset56[base+p];k<offset56[base+p+1];k++){
   auto a=entries56[k];auto &row=pending56[a.dst];if(row.empty())touched56.push_back(a.dst);row.push_back(a.ordinal);
  }
 }
 for(uint32_t i:touched56)std::sort(pending56[i].begin(),pending56[i].end());
}
void receive56(int i,Cell& b,bool learning){
 for(uint32_t ord:pending56[i]){
  if(ord<LR){if(!isolated37)receive(loc[size_t(i)*LR+ord],b,i,hist.data(),learning);}
  else if(ord<LR+BR){if(!isolated37&&bridge_on&&i>=H)receive(br[size_t(i-H)*BR+ord-LR],b,i,hist.data(),learning);}
  else if(enabled31&&!starts31.empty())receive(bank31[starts31[i]+ord-LR-BR],b,i,hist.data(),false);
 }
}
}
extern "C" void advance(const float* visual,const float* sound,int steps,int learning,float reward,float *out){
// Continuous membrane, ionic, synaptic and glial states across calls.
#pragma omp parallel for
for(int i=0;i<N;i++)cell[i].spikes=0;
for(int step=0;step<steps;step++,t++){
prepare56();
// Gather from immutable past ring, then publish all next spikes after barrier.
#pragma omp parallel for schedule(static)
for(int i=0;i<N;i++){
auto &b=cell[i];auto &z=zone[b.zone];if(bio36==2&&t%10==0)modulate33(b,z);else if(bio36==1&&t%10==0){for(int k=0;k<F;k++){float target=occ(z.f[k],b.affinity[k])-occ(base[k],b.affinity[k]);b.rx[k]+=(target-b.rx[k])/(k==20||k==21?5.f:30.f);}apply_mod(b.rx,b.mod);}const Mod& m=bio36?b.mod:static_cast<const Mod&>(z);b.auto_gaba*=auto_decay36;float oldais=b.c[1].v;float gap=0;if(!isolated37&&b.gap>=0)gap=.025f*(prev_soma[b.gap]-prev_soma[i]);
for(auto &c:b.c){c.s[0]*=.967216f;c.s[1]*=.998668f;c.s[2]*=.991701f;c.s[3]*=(gaba36>0?gaba36:.987578f);c.s[4]*=.999334f;}
receive56(i,b,learning);rec29_step(i);chain_receive(i,b);multi_receive(i,b);concept_receive(i,b);lex_receive(i,b);f27_receive(i,b);u27_receive(i,b);
float diag[C],rhs[C],naI[C],kI[C],clI[C],caI[C],pump[C];float cost=0;
for(int c=0;c<C;c++){auto &a=b.c[c];float v=a.v;auto &gt=tab[std::clamp(int((v+120)*10+.5f),0,2000)];for(int k=0;k<G;k++)a.g[k]+=(gt.inf[k]-a.g[k])*gt.a[k]*(b.type==4&&(k==1||k==2)?1.25f:1.f);auto *g=a.g;auto *d=bio36?b.individual[c]:dens[c];float ex=b.type<4?1.f:(b.type==4?1.1f:.8f);float na=(d[0]*g[0]*g[0]*g[0]*g[1]+d[1]*g[3])*ex;float potassium=d[2]*fourth(g[2])*(b.type==4?1.5f:1.f)+d[3]*g[4]*g[4]*g[4]*g[5]+d[4]*g[6]*m.km*(b.type==4?.35f:1.f)+d[8]*sq(a.ca)/(sq(a.ca)+.1225f)+d[9]*a.ca/(a.ca+1.5f)*g[8];float hc=d[5]*g[7]*m.hcn;float calcium=(d[6]*sq(g[8])+d[7]*sq(g[9])*g[10])*m.camod;float nmda_num=a.s[1]+rec29_g(i,c,1);float nmda=nmda_num==0.f?0.f:nmda_num/(1+.28f*expf(cl(-.062f*v,-8,8)))*m.coag;float gc=calcium+.08f*nmda;float e=(a.s[0]+rec29_g(i,c,0))+(a.s[2]+rec29_g(i,c,2))+.92f*nmda+m.direct;float inh=a.s[3]+rec29_g(i,c,3)+m.gly*cap[c]+(c==0?b.auto_gaba:0);potassium+=a.s[4]+rec29_g(i,c,4)+m.girk;float leak=d[10];pump[c]=chem_on?.06f*b.atp*(a.na/12)*(a.na/12)/(.5f+sq(a.na/12))*z.ko/(z.ko+2):0;float I=(c==0?(i<H?visual[i]:sound[i-H]):0);if(c==0)I+=b.home+gap;float effective_cap=cap[c]*cap_mult37;diag[c]=effective_cap/DT+na+potassium+hc+gc+e+inh+leak;rhs[c]=effective_cap*v/DT+na*a.revNa+potassium*a.revK-34*hc+gc*a.revCa+inh*a.revCl+leak_rev37*leak-pump[c]+I;
naI[c]=na*(v-a.revNa)+.65f*e*v+.5f*hc*(v+34);kI[c]=potassium*(v-a.revK)+.35f*e*v+.5f*hc*(v+34);clI[c]=inh*(v-a.revCl);caI[c]=gc*(v-a.revCa);cost+=pump[c];}
for(int c=1;c<C;c++){diag[c]+=ax[c];diag[parent[c]]+=ax[c];}
for(int c=C-1;c>0;c--){float r=ax[c]/diag[c];diag[parent[c]]-=ax[c]*r;rhs[parent[c]]+=r*rhs[c];}rhs[0]/=diag[0];for(int c=1;c<C;c++)rhs[c]=(rhs[c]+ax[c]*rhs[parent[c]])/diag[c];
for(int c=0;c<C;c++){auto &a=b.c[c];a.v=rhs[c];if(!std::isfinite(a.v)||a.v<-150||a.v>150)bad[i]++;minv[i]=std::min(minv[i],a.v);maxv[i]=std::max(maxv[i],a.v);if(chem_on){float k=.00006f/cap[c];float nn=a.na+DT*(-k*(naI[c]+3*pump[c])+(12-a.na)/5000),kk=a.ki+DT*(-k*(kI[c]-2*pump[c])+(140-a.ki)/5000);float clset=bio36?cl(130*z.ko/a.ki+3.75f,3.f,25.f):7.f;float cc=a.cl+DT*(k*clI[c]+(clset-a.cl)/1500),ca=a.ca+DT*(-.0015f*caI[c]+(.05f-a.ca)/80);if(!std::isfinite(nn)||!std::isfinite(kk)||!std::isfinite(cc)||!std::isfinite(ca)||nn<5||nn>45||kk<100||kk>155||cc<3||cc>25||ca<.005f||ca>30)ionic_limits[i]++;a.na=cl(nn,5,45);a.ki=cl(kk,100,155);a.cl=cl(cc,3,25);a.ca=cl(ca,.005f,30);b.kout+=DT*k*(kI[c]-2*pump[c]);if(t%10==0){a.revNa=26.73f*logf(145/a.na);a.revK=26.73f*logf(z.ko/a.ki);a.revCl=26.73f*logf(a.cl/130);a.revCa=13.365f*logf(2000/a.ca);}}}
if(chem_on)b.atp=cl(b.atp+DT*((1-b.atp)/2000-.000002f*cost),.1f,1.f);
uint8_t spike=oldais<-15&&b.c[1].v>=-15;hist[(t%Q)*N+i]=spike;if(chem37)sp37[i]+=spike;b.spikes+=spike;ever[i]|=spike;b.post=b.post*.996008f+spike;b.pre=b.pre*.995012f+spike;b.rate=b.rate*.999f+.001f*spike;b.load=b.load*.999f+.001f*spike;
if(learning&&spike){for(int k=0;k<LR;k++){auto &s=loc[(size_t)i*LR+k];if(s.exc){s.elig=cl(s.elig+.01f*prev_pre[s.pre],-.2f,.2f);}}}
}
{auto &v=active57[t%Q];v.clear();const uint8_t* ring=hist.data()+size_t(t%Q)*N;for(int p=0;p<N;p++)if(ring[p])v.push_back(p);}
lex_monitor();
// Snapshot gap junction voltages and pre-spike traces only after all cells advance.
#pragma omp parallel for
for(int i=0;i<N;i++){prev_soma[i]=cell[i].c[0].v;prev_pre[i]=cell[i].pre;}
// Slow extracellular chemistry and modulatory update on disjoint zones.
if(t%10==0){
#pragma omp parallel for
for(int j=0;j<Z;j++){auto &z=zone[j];float activity=0,kout=0,ca=0,excit_activity=0,inhib_activity=0;for(int i=j*100;i<(j+1)*100;i++){activity+=cell[i].load;if(cell[i].type<4)excit_activity+=cell[i].load;else inhib_activity+=cell[i].load;kout+=cell[i].kout;cell[i].kout=0;ca+=cell[i].c[0].ca;}activity/=100;ca/=100;kout/=100;if(chem_on){z.glia=cl(z.glia+.01f*(activity+std::max(0.f,z.ko-3.5f)-z.glia),0,2);z.ko=cl(z.ko+kout*.02f-.005f*(z.ko-3.5f)*(1+z.glia),2.5f,8);for(int k=0;k<F;k++)z.f[k]+=(base[k]-z.f[k])/tau[k];z.f[20]+=(bio36==2?excit_activity/80.f:activity)*.01f;z.f[21]+=(bio36==2?inhib_activity/20.f:activity)*.003f;z.f[5]+=activity*.005f;z.f[7]+=std::max(0.f,ca-.05f)*.0004f;z.f[8]+=ca*.0001f;z.f[6]+=z.glia*.0003f;z.f[20]=std::max(0.f,z.f[20]-.02f*z.glia*z.f[20]);z.f[1]=cl(z.f[1]+.01f*reward,0,1);modulate(z);}}
if(chem37&&chem_on)cycle37();
if(learning){
#pragma omp parallel for
for(int i=0;i<N;i++){auto &b=cell[i];b.home=cl(b.home+.02f*(.005f-b.rate),-10,10);for(int k=0;k<LR;k++){auto &s=loc[(size_t)i*LR+k];if(s.exc){float old=s.w;s.w=cl(s.w+.002f*(reward+(bio36?b.mod.plastic:zone[b.zone].plastic))*s.elig,.005f,1.5f);changed[i]+=s.w!=old;s.elig*=.999f;}}}}
}
}
#pragma omp parallel for
for(int i=0;i<N;i++)out[i]=cell[i].spikes;}
extern "C" void summary(double* o){for(int k=0;k<16;k++)o[k]=0;o[0]=N;o[1]=t*DT;o[2]=1e9;o[3]=-1e9;o[4]=1e9;o[5]=0;o[6]=1e9;o[7]=1e9;o[8]=0;for(int i=0;i<N;i++){o[2]=std::min(o[2],(double)minv[i]);o[3]=std::max(o[3],(double)maxv[i]);o[9]+=ever[i];o[10]+=bad[i];o[11]+=arrivals[i];o[12]+=relsum[i];o[13]+=changed[i];o[14]+=cell[i].spikes;o[6]=std::min(o[6],(double)cell[i].atp);for(auto &c:cell[i].c){o[4]=std::min(o[4],(double)c.ca);o[5]=std::max(o[5],(double)c.ca);}}for(auto &z:zone){o[7]=std::min(o[7],(double)z.ko);o[8]=std::max(o[8],(double)z.ko);o[15]+=z.glia/Z;}}

extern "C" void local_weights(float* w,int load){for(size_t i=0;i<loc.size();i++){if(load)loc[i].w=w[i];else w[i]=loc[i].w;}}
extern "C" void soma(float* w){for(int i=0;i<N;i++)w[i]=cell[i].c[0].v;}
// Diagnostic reset for independent probe episodes only. Weights and homeostasis retained.
extern "C" void reset_probe(){if(chem37)init_cycle37();rec29_reset();reset31();std::fill(hist.begin(),hist.end(),0);for(auto &v:active57)v.clear();for(auto &z:zone){for(int k=0;k<F;k++)z.f[k]=base[k];z.ko=3.5f;z.glia=.1f;modulate(z);}
#pragma omp parallel for
for(int i=0;i<N;i++){auto &b=cell[i];b.atp=1;b.pre=b.post=b.rate=b.spikes=b.load=b.kout=0;reset_bio36(b);prev_soma[i]=-68;prev_pre[i]=0;for(auto &c:b.c)reset_comp(c);for(int k=0;k<LR;k++){auto &s=loc[(size_t)i*LR+k];s.r=1;s.u=0;s.elig=0;s.last=t;}if(i>=H)for(int k=0;k<BR;k++){auto &s=br[(size_t)(i-H)*BR+k];s.r=1;s.u=0;s.elig=0;s.last=t;}}}

// V21: local centered cross-covariance of actual sensory and teacher spikes.
// Each contact reads only its presynaptic and postsynaptic activity history.
extern "C" void contrast_bridge(const float* patterns,int rows,float gain,float retain){
#pragma omp parallel for
for(int i=H;i<N;i++){
 float my=0;for(int q=0;q<rows;q++)my+=std::min(1.f,patterns[(size_t)q*N+i]);my/=rows;
 for(int k=0;k<BR;k++){
  auto &s=br[(size_t)(i-H)*BR+k];float mx=0,xy=0;
  for(int q=0;q<rows;q++){const float* a=patterns+(size_t)q*N;float x=std::min(1.f,a[s.pre]),y=std::min(1.f,a[i]);mx+=x;xy+=x*y;}
  mx/=rows;xy/=rows;float cov=xy-mx*my;
  float old=s.w;float desired=cl(gain*(s.exc?cov:-cov),0.f,1.5f);
  s.w=cl(retain*old+(1-retain)*desired,0.f,1.5f);changed[i]+=s.w!=old;
 }
}}

// V21 streaming local sufficient statistics; no episode matrix in host memory.
namespace {std::vector<float> cov_sum,cov_joint;uint32_t cov_rows=0;}
extern "C" void begin_cov(){cov_sum.assign(N,0.f);cov_joint.assign(br.size(),0.f);cov_rows=0;}
extern "C" void observe_cov(){
 if(cov_sum.size()!=(size_t)N||cov_joint.size()!=br.size())begin_cov();
#pragma omp parallel for
 for(int i=0;i<N;i++)cov_sum[i]+=std::min(1.f,cell[i].spikes);
#pragma omp parallel for
 for(int i=H;i<N;i++){float y=std::min(1.f,cell[i].spikes);if(y==0)continue;for(int k=0;k<BR;k++){size_t z=(size_t)(i-H)*BR+k;cov_joint[z]+=std::min(1.f,cell[br[z].pre].spikes)*y;}}
 cov_rows++;
}
extern "C" int consolidate_cov(float gain,float retain){if(!cov_rows||cov_sum.size()!=(size_t)N||cov_joint.size()!=br.size())return -1;
#pragma omp parallel for
 for(int i=H;i<N;i++){float my=cov_sum[i]/cov_rows;for(int k=0;k<BR;k++){size_t z=(size_t)(i-H)*BR+k;auto &s=br[z];float mx=cov_sum[s.pre]/cov_rows,xy=cov_joint[z]/cov_rows;float cov=xy-mx*my,old=s.w;float desired=cl(gain*(s.exc?cov:-cov),0.f,1.5f);s.w=cl(retain*old+(1-retain)*desired,0.f,1.5f);changed[i]+=s.w!=old;}}
 return 0;
}

// Full dynamic checkpoint, native ABI (same executable/architecture only).
// Use only trusted, hash-verified files. Initialize matching topology before load.
namespace {
struct StateHeader {uint64_t magic,version;uint32_t cells,topology,time,bridge,chemistry,cell_bytes,syn_bytes,zone_bytes,cov_count;};
template<class T> bool write_vec(FILE* f,const std::vector<T>& a){return fwrite(a.data(),sizeof(T),a.size(),f)==a.size();}
template<class T> bool read_vec(FILE* f,std::vector<T>& a){return fread(a.data(),sizeof(T),a.size(),f)==a.size();}
}
extern "C" int save_state(const char* path){
 FILE* f=fopen(path,"wb");if(!f)return -1;
 StateHeader h{};h.magic=0x42494f3231535441ULL;h.version=2;h.cells=N;h.topology=seed;h.time=t;h.bridge=bridge_on;h.chemistry=chem_on;h.cell_bytes=sizeof(Cell);h.syn_bytes=sizeof(Syn);h.zone_bytes=sizeof(Zone);h.cov_count=cov_rows;
 bool ok=fwrite(&h,sizeof(h),1,f)==1&&write_vec(f,cell)&&write_vec(f,loc)&&write_vec(f,br)&&write_vec(f,zone)&&write_vec(f,hist)&&write_vec(f,ever)&&write_vec(f,prev_soma)&&write_vec(f,prev_pre)&&write_vec(f,arrivals)&&write_vec(f,releases)&&write_vec(f,bad)&&write_vec(f,changed)&&write_vec(f,relsum)&&write_vec(f,minv)&&write_vec(f,maxv)&&(!cov_rows||(write_vec(f,cov_sum)&&write_vec(f,cov_joint)));
 if(fclose(f))ok=false;return ok?0:-2;
}
extern "C" int load_state(const char* path){
 index56_ready=false;
 FILE* f=fopen(path,"rb");if(!f)return -1;StateHeader h{};
 bool ok=fread(&h,sizeof(h),1,f)==1&&h.magic==0x42494f3231535441ULL&&h.version==2&&h.cells==(uint32_t)N&&h.topology==(uint32_t)seed&&h.bridge<=1&&h.chemistry<=1&&h.cell_bytes==sizeof(Cell)&&h.syn_bytes==sizeof(Syn)&&h.zone_bytes==sizeof(Zone);
 if(!ok){fclose(f);return -2;}
 ok=read_vec(f,cell)&&read_vec(f,loc)&&read_vec(f,br)&&read_vec(f,zone)&&read_vec(f,hist)&&read_vec(f,ever)&&read_vec(f,prev_soma)&&read_vec(f,prev_pre)&&read_vec(f,arrivals)&&read_vec(f,releases)&&read_vec(f,bad)&&read_vec(f,changed)&&read_vec(f,relsum)&&read_vec(f,minv)&&read_vec(f,maxv);
 if(ok&&h.cov_count){cov_sum.resize(N);cov_joint.resize(br.size());ok=read_vec(f,cov_sum)&&read_vec(f,cov_joint);}else{cov_sum.clear();cov_joint.clear();}
 ok=ok&&fgetc(f)==EOF;
 fclose(f);if(!ok)return -3;t=h.time;bridge_on=h.bridge;chem_on=h.chemistry;cov_rows=h.cov_count;return 0;
}
// V23.1 extension: isolated teacher event permits local associative overwrite.
// No class IDs supplied to the update. Only synapse pre/post activity.
extern "C" int chain_revise(int link,float rate,float target_weight){
 if(link<0||link>1||chain_ids.empty()||rate<0||rate>1||target_weight<0||target_weight>3)return -1;
 int K=CL*WIDTH;
 for(int j=0;j<K;j++)for(int k=0;k<K;k++){
  auto &s=chain_syn[(link*K+j)*K+k];
  float pre=std::min(1.f,cell[s.pre].spikes),post=std::min(1.f,cell[chain_ids[(link+1)*K+j]].spikes);
  s.w=cl(s.w+rate*pre*(target_weight*post-s.w),0.f,3.f);
 }
 return 0;
}
// Native extension snapshot; parent save_state/load_state is separate.
// Both files are required for a V23 continuation.
namespace {struct ChainHeader{uint64_t magic;uint32_t cells,topology,time,mask,rows0,rows1,syn_bytes;};}
extern "C" int chain_save(const char* path){
 if(chain_ids.empty())return -1;FILE* f=fopen(path,"wb");if(!f)return -1;
 ChainHeader h{};h.magic=0x42494f323343484eULL;h.cells=N;h.topology=seed;h.time=t;h.mask=chain_mask;h.rows0=chain_rows[0];h.rows1=chain_rows[1];h.syn_bytes=sizeof(Syn);
 bool ok=fwrite(&h,sizeof(h),1,f)==1&&write_vec(f,chain_syn)&&write_vec(f,chain_joint)&&write_vec(f,chain_marg);if(fclose(f))ok=false;return ok?0:-2;
}
extern "C" int chain_load(const char* path){
 if(chain_ids.empty())return -1;FILE* f=fopen(path,"rb");if(!f)return -1;ChainHeader h{};
 bool ok=fread(&h,sizeof(h),1,f)==1&&h.magic==0x42494f323343484eULL&&h.cells==(uint32_t)N&&h.topology==(uint32_t)seed&&h.time==t&&h.mask<=3&&h.syn_bytes==sizeof(Syn);
 // Read into temporary copies to avoid partial mutation on malformed input.
 auto s=chain_syn;auto j=chain_joint;auto m=chain_marg;
 ok=ok&&read_vec(f,s)&&read_vec(f,j)&&read_vec(f,m)&&fgetc(f)==EOF;fclose(f);
 if(!ok)return -2;chain_syn.swap(s);chain_joint.swap(j);chain_marg.swap(m);chain_mask=h.mask;chain_rows[0]=h.rows0;chain_rows[1]=h.rows1;return 0;
}
namespace {struct MultiHeader {uint64_t magic;uint32_t cells,topology,time,roles,classes,width,links,enabled,syn_bytes;};}
// Matching executable and topology, trusted hash-verified native snapshot only.
extern "C" int multi_save(const char* path){
 if(mpaths.empty())return -1;FILE* f=fopen(path,"wb");if(!f)return -1;MultiHeader h{};h.magic=0x42494f32344d554cULL;h.cells=N;h.topology=seed;h.time=t;h.roles=mr;h.classes=mc;h.width=mw;h.links=mpaths.size();h.enabled=menabled;h.syn_bytes=sizeof(Syn);
 bool ok=fwrite(&h,sizeof(h),1,f)==1&&write_vec(f,mids)&&write_vec(f,mkind);
 for(auto &p:mpaths){int a[4]={p.from,p.to,p.enabled?1:0,p.rows};ok=ok&&fwrite(a,sizeof(int),4,f)==4;}
 ok=ok&&write_vec(f,msyn)&&write_vec(f,mjoint)&&write_vec(f,mmarg);if(fclose(f))ok=false;return ok?0:-2;
}
extern "C" int multi_load(const char* path){
 if(mpaths.empty())return -1;FILE* f=fopen(path,"rb");if(!f)return -1;MultiHeader h{};
 bool ok=fread(&h,sizeof(h),1,f)==1&&h.magic==0x42494f32344d554cULL&&h.cells==(uint32_t)N&&h.topology==(uint32_t)seed&&h.time==t&&h.roles==(uint32_t)mr&&h.classes==(uint32_t)mc&&h.width==(uint32_t)mw&&h.links==mpaths.size()&&h.enabled<=1&&h.syn_bytes==sizeof(Syn);
 auto ids=mids;auto kind=mkind;auto paths=mpaths;auto syn=msyn;auto joint=mjoint;auto marg=mmarg;
 ok=ok&&read_vec(f,ids)&&read_vec(f,kind)&&ids==mids&&kind==mkind;
 for(auto &p:paths){int a[4]={};ok=ok&&fread(a,sizeof(int),4,f)==4&&a[0]==p.from&&a[1]==p.to&&(a[2]==0||a[2]==1)&&a[3]>=0;p.enabled=a[2]!=0;p.rows=a[3];}
 ok=ok&&read_vec(f,syn)&&read_vec(f,joint)&&read_vec(f,marg)&&fgetc(f)==EOF;fclose(f);if(!ok)return -2;
 // Reject altered fixed topology and out-of-range or nonfinite state.
 for(size_t j=0;j<syn.size();j++){auto &s=syn[j];auto &o=msyn[j];if(s.pre!=o.pre||s.d!=o.d||s.comp!=o.comp||s.exc!=o.exc||!std::isfinite(s.w)||s.w<0||s.w>3||!std::isfinite(s.r)||s.r<0||s.r>1||!std::isfinite(s.u)||s.u<0||s.u>1||!std::isfinite(s.elig)||s.last>t)return -3;}
 for(float x:joint)if(!std::isfinite(x)||x<0)return -3;for(float x:marg)if(!std::isfinite(x)||x<0)return -3;
 msyn.swap(syn);mjoint.swap(joint);mmarg.swap(marg);mpaths.swap(paths);menabled=h.enabled!=0;return 0;
}

// Constant-family hypothesis: repeated teacher activation establishes an output
// independent of the input. This is a supplied inductive prior, not a discovered law.
extern "C" int multi_constant_update(int l,float strength){
 if(l<0||l>=(int)mpaths.size()||strength<0||strength>3)return -1;
 auto &p=mpaths[l];for(int j=0;j<mk;j++){bool y=cell[mids[p.to*mk+j]].spikes>0;for(int k=0;k<mk;k++)msyn[p.first+j*mk+k].w=y?strength:0.f;}return 0;
}
// V25 extension checkpoint (matching native executable; trusted hash-verified files).
// Must be stored with the V21 base snapshot and active V23/V24 extensions.
namespace {struct ConceptHeader{uint64_t magic;uint32_t cells,topology,time,sources,targets,fan,enabled,rng,syn_bytes;uint64_t rewired,learned;};}
extern "C" int concept_save(const char* path){
 if(!csn)return -1;FILE* f=fopen(path,"wb");if(!f)return -1;ConceptHeader h{};h.magic=0x42494f3235434f4eULL;h.cells=N;h.topology=seed;h.time=t;h.sources=csn;h.targets=ctn;h.fan=cfan;h.enabled=cenabled;h.rng=crng;h.syn_bytes=sizeof(Syn);h.rewired=crewired;h.learned=clearned;
 bool ok=fwrite(&h,sizeof(h),1,f)==1&&write_vec(f,csrc)&&write_vec(f,cdst)&&write_vec(f,cuses)&&write_vec(f,csyn);if(fclose(f))ok=false;return ok?0:-2;
}
extern "C" int concept_load(const char* path){
 if(!csn)return -1;FILE* f=fopen(path,"rb");if(!f)return -1;ConceptHeader h{};
 bool ok=fread(&h,sizeof(h),1,f)==1&&h.magic==0x42494f3235434f4eULL&&h.cells==(uint32_t)N&&h.topology==(uint32_t)seed&&h.time==t&&h.sources==(uint32_t)csn&&h.targets==(uint32_t)ctn&&h.fan==(uint32_t)cfan&&h.enabled<=1&&h.rng&&h.syn_bytes==sizeof(Syn);
 auto src=csrc;auto dst=cdst;auto use=cuses;auto syn=csyn;ok=ok&&read_vec(f,src)&&read_vec(f,dst)&&read_vec(f,use)&&read_vec(f,syn)&&src==csrc&&dst==cdst&&fgetc(f)==EOF;fclose(f);if(!ok)return -2;
 uint64_t total=0;for(int j=0;j<ctn;j++){if(use[j]<0)return -3;total+=use[j];std::vector<int> seen;for(int k=0;k<cfan;k++){size_t z=(size_t)j*cfan+k;auto &s=syn[z];auto &o=csyn[z];if(!std::binary_search(src.begin(),src.end(),(int)s.pre)||std::find(seen.begin(),seen.end(),s.pre)!=seen.end()||s.d!=o.d||s.comp!=o.comp||s.exc!=o.exc||s.last>t||!std::isfinite(s.w)||s.w<0||s.w>3||!std::isfinite(s.r)||s.r<0||s.r>1||!std::isfinite(s.u)||s.u<0||s.u>1||!std::isfinite(s.elig))return -3;seen.push_back(s.pre);}}
 if(total!=h.learned)return -3;cuses.swap(use);csyn.swap(syn);cenabled=h.enabled;crng=h.rng;crewired=h.rewired;clearned=h.learned;return 0;
}

extern "C" int lex_kinetics(int enabled,float tr,float tu,float nmda,float gabab,float scale){if(tr<=0||tu<=0||nmda<0||gabab<0||scale<=0)return -1;lexical_fast=enabled!=0;lex_tau_r=tr;lex_tau_u=tu;lex_nmda=nmda;lex_gabab=gabab;lex_scale=scale;return 0;}

// Episode-window eligibility bridge: capture measured presynaptic spikes,
// associate later postsynaptic spikes. No host-supplied class or intermediate ID.
// Experimental window-level trace, not a calibrated molecular eligibility model.
extern "C" int f30_capture_pre(int l){
 if(l<0||l>=(int)flinks.size())return -1;
 auto &p=flinks[l];p.trace30.resize(p.src.size());
 for(size_t k=0;k<p.src.size();k++)p.trace30[k]=f27_act(p.src[k]);
 p.pending30=true;return 0;
}
extern "C" int f30_observe_post(int l,float retention){
 if(l<0||l>=(int)flinks.size()||!std::isfinite(retention)||retention<=0||retention>1)return -1;
 auto &p=flinks[l];if(!p.pending30)return -2;
 for(size_t k=0;k<p.src.size();k++)p.x[k]+=retention*p.trace30[k];
 for(size_t j=0;j<p.dst.size();j++){
  float y=f27_act(p.dst[j]);p.y[j]+=y;
  for(size_t k=0;k<p.src.size();k++)p.xy[j*p.src.size()+k]+=retention*p.trace30[k]*y;
 }
 p.n++;p.pending30=false;std::fill(p.trace30.begin(),p.trace30.end(),0.f);return 0;
}

// Switch profiles only at an experimental episode boundary. Disabling or
// reconfiguring clears the new receptor states; it is not a physical reset model.
extern "C" int receptor29(int on,float te,float tn,float ts,float ti,float tb,float tr,float tu,float nmda,float gabab,float scale){
 const float p[]={te,tn,ts,ti,tb,tr,tu,nmda,gabab,scale};for(float x:p)if(!std::isfinite(x))return -1;
 if(N<=0||on<0||on>1||te<=0||tn<=0||ts<=0||ti<=0||tb<=0||tr<=0||tu<=0||nmda<0||gabab<0||scale<=0)return -1;
 rec29_on=on!=0;rec29.assign(rec29_on?N:0,{});const float tau[]={te,tn,ts,ti,tb};for(int k=0;k<5;k++)rec29_decay[k]=expf(-DT/tau[k]);
 rec29_tr=tr;rec29_tu=tu;rec29_nmda=nmda;rec29_gabab=gabab;rec29_scale=scale;return 0;
}
// Import immutable graph contact/weight export for scale-migration probes.
// Validate entire graph first; no partial mutation on invalid input.
extern "C" int graph29_import(int n,const int* p,const float* w){
 if(fgroups<2||n<0||n>5000000||!p||!w)return -1;
 std::vector<std::vector<F27Edge>> fresh(N);
 for(int k=0;k<n;k++){
  int dst=p[5*k],src=p[5*k+1],l=p[5*k+2],d=p[5*k+3],ex=p[5*k+4];
  if(dst<foffset||src<foffset||dst>=foffset+fgroups*S27||src>=foffset+fgroups*S27||(dst%5==0&&ex!=1)||l<0||l>4096||d<1||d>=Q||ex<0||ex>1||(src%5!=0)!=bool(ex)||!std::isfinite(w[k])||w[k]<0||w[k]>3)return -2;
  F27Edge z{};make_syn(z.s,src,dst,l,false);z.s.comp=0;z.s.exc=ex;z.s.w=w[k];z.s.d=d;z.s.last=t;z.link=l;fresh[dst].push_back(z);
 }
 int maxlink=-1;for(int k=0;k<n;k++)maxlink=std::max(maxlink,p[5*k+2]);fedges.swap(fresh);fen.assign(maxlink+1,1);flinks.clear();return 0;
}
// Fixed local E->I relay inside a retrieved semantic assembly. It carries
// activity (not a host-selected label) to that assembly's veto interneurons.
extern "C" int relay29(int group,int link,float weight){
 if(group<0||group>=fgroups||link<0||link>=(int)fen.size()||!std::isfinite(weight)||weight<=0||weight>3)return -1;
 for(int j=0;j<I27;j++)for(int k=0;k<W27;k++)f27_add(link,fi(group,j),fe(group,k),true,weight,1);
 return 0;
}
// Native base+bank stream checkpoint. Other cognitive graphs remain frozen and disabled.
// Only load trusted, SHA256-verified snapshots from the same solver ABI.
namespace {struct BankHeader31 {uint64_t magic,count,parent,updates;uint32_t cells,topology,time,syn_bytes,enabled;};}
extern "C" int bank31_save(const char* path){
 if(bank31.empty())return -1;FILE* f=fopen(path,"wb");if(!f)return -2;
 BankHeader31 h{};h.magic=0x42494f3331424e4bULL;h.count=bank31.size();h.parent=parent_slots31;h.updates=updates31;h.cells=N;h.topology=seed;h.time=t;h.syn_bytes=sizeof(Syn);h.enabled=enabled31;
 bool ok=fwrite(&h,sizeof(h),1,f)==1&&write_vec(f,bank31);if(fclose(f))ok=false;return ok?0:-3;
}
extern "C" int bank31_load(const char* path){
 index56_ready=false;
 if(bank31.empty())return -1;FILE* f=fopen(path,"rb");if(!f)return -2;BankHeader31 h{};
 bool ok=fread(&h,sizeof(h),1,f)==1&&h.magic==0x42494f3331424e4bULL&&h.count==bank31.size()&&h.parent==parent_slots31&&h.cells==(uint32_t)N&&h.topology==(uint32_t)seed&&h.time==t&&h.syn_bytes==sizeof(Syn)&&h.enabled<=1;
 if(!ok){fclose(f);return -3;}
 // V62: trusted manifest-backed migrated topology; validate explicit contact fields without
 // allocating an additional full 24.5-million-contact copy in RAM.
 Syn q{};for(size_t k=0;k<bank31.size();k++){auto &s=bank31[k];if(fread(&q,sizeof(q),1,f)!=1||q.pre>=uint32_t(N)||q.d==0||q.d>=Q||q.comp>=C||q.exc>1||q.last>t||!std::isfinite(q.w)||q.w<0||q.w>.1f||!std::isfinite(q.r)||q.r<0||q.r>1||!std::isfinite(q.u)||q.u<0||q.u>1||!std::isfinite(q.elig)){fclose(f);return -4;}}
 if(fgetc(f)!=EOF||fseek(f,sizeof(h),SEEK_SET)){fclose(f);return -5;}
 ok=read_vec(f,bank31);fclose(f);if(!ok)return -6;updates31=h.updates;enabled31=h.enabled!=0;return 0;
}

// V34: physical error comparator and window-level, error-gated associative update.
// Groups and phase boundaries are engineered. No target state ID or chosen old
// transition is supplied to the learning API. Read only measured spike activity.
namespace {
struct Reflect34 {int motor,hip,forward,reverse;float elig;int explore=-1, cortex=-1;};
std::vector<Reflect34> reflect34;std::vector<int> real34,pred34,goal34,err34;
void clear34(){reflect34.clear();real34.clear();pred34.clear();goal34.clear();err34.clear();}
bool valid34(int g){return g>=0&&g<fgroups;}
void pair34(int l,int src,int dst,float w,bool ex,int delay){
 int ns=ex?W27:I27;int sites=std::max(1,int(std::ceil(w/(ns*3.f))));for(int j=0;j<W27;j++)for(int k=0;k<ns;k++)for(int q=0;q<sites;q++)f27_add(l,fe(dst,j),ex?fe(src,k):fi(src,k),ex,w/(ns*sites),delay);
}
void erase34(int l){for(auto &row:fedges)row.erase(std::remove_if(row.begin(),row.end(),[l](const F27Edge& z){return z.link==l;}),row.end());}
}
extern "C" int fixed34(int link,int src,int dst,float gain,int excitatory,int delay){
 if(link<0||link>=(int)fen.size()||!valid34(src)||!valid34(dst)||!std::isfinite(gain)||gain<0||gain>40||delay<1||delay>=Q||(excitatory!=0&&excitatory!=1))return -1;
 pair34(link,src,dst,gain,excitatory!=0,delay);return 0;
}
extern "C" int register34(int n,const int* actual,const int* predicted,const int* goal,const int* error){
 if(n<2||n>512)return -1;for(int k=0;k<n;k++)if(!valid34(actual[k])||!valid34(predicted[k])||!valid34(goal[k])||!valid34(error[k]))return -2;
 clear34();real34.assign(actual,actual+n);pred34.assign(predicted,predicted+n);goal34.assign(goal,goal+n);err34.assign(error,error+n);return 0;
}
extern "C" int motor34(int motor,int hip,int forward,int reverse){
 if(!valid34(motor)||!valid34(hip)||forward<0||reverse<0||forward>=(int)fen.size()||reverse>=(int)fen.size()||forward==reverse)return -1;
 for(auto &r:reflect34)if(r.motor==motor||r.hip==hip||r.forward==forward||r.reverse==reverse||r.forward==reverse||r.reverse==forward)return -2;
 reflect34.push_back({motor,hip,forward,reverse,0});return 0;
}
extern "C" void capture34(){for(auto &r:reflect34)r.elig=f27_act(r.motor);}
// Episode-boundary local teaching: surprise gates the trace, observed activity
// defines the new forward and reverse associations. No host-supplied mismatch.
// Deterministic transition prior; ambiguous actual observations are rejected.
extern "C" int adapt34(float gain,int delay){
 if(real34.empty()||!std::isfinite(gain)||gain<=0||gain>3||delay<1||delay>=Q)return -1;
 int actual=-1,eligible=-1;int n=0,m=0;bool error=false;
 for(size_t k=0;k<real34.size();k++)if(f27_act(real34[k])>=.5f){actual=k;n++;if(f27_act(err34[k])>=.25f)error=true;}
 for(size_t k=0;k<reflect34.size();k++)if(reflect34[k].elig>=.5f){eligible=k;m++;}
 if(n!=1||m!=1||!error){for(auto &r:reflect34)r.elig=0;return 0;}
 auto &r=reflect34[eligible];erase34(r.forward);erase34(r.reverse);if(r.cortex>=0)erase34(r.cortex);
 pair34(r.forward,r.hip,pred34[actual],gain,true,delay);
 pair34(r.reverse,goal34[actual],r.motor,gain,true,delay);
 for(auto &q:reflect34)q.elig=0;return 1;
}

// Register optional learned exploration and cortical replay paths. They use
// the same action eligibility and never receive an outcome class from host.
extern "C" int auxiliary34(int motor,int explore,int cortex){
 if(explore<0||cortex<0||explore>=int(fen.size())||cortex>=int(fen.size())||explore==cortex)return -1;
 for(auto &r:reflect34)if(r.motor==motor){r.explore=explore;r.cortex=cortex;return 0;}return -2;
}
extern "C" int visit34(){
 int n=0,m=0;Reflect34* r=nullptr;for(int a:real34)n+=f27_act(a)>=.5f;
 for(auto &q:reflect34)if(q.elig>=.5f){r=&q;m++;}
 if(n!=1||m!=1||r->explore<0)return 0;
 int changes=0;for(auto &row:fedges)for(auto &z:row)if(z.link==r->explore&&z.s.w>0){z.s.w=0;changes++;}return changes;
}

extern "C" void audit36(float* out){for(int i=0;i<N;i++){auto &b=cell[i];auto *a=out+i*11; a[0]=b.type;a[1]=ever[i];a[2]=bad[i];a[3]=ionic_limits[i];a[4]=b.c[0].v;a[5]=b.c[0].cl;a[6]=b.c[0].na;a[7]=b.c[0].ki;a[8]=b.c[0].ca;a[9]=b.atp;float d=0;for(int c=0;c<C;c++)for(int k=0;k<G;k++)d+=b.individual[c][k];a[10]=d;}}

extern "C" int ligand36(int j,int f,float level){if(j<0||j>=Z||f<0||f>=F||!std::isfinite(level)||level<0)return -1;zone[j].f[f]=level;return 0;}
extern "C" void receptors_audit36(float* out){for(int i=0;i<N;i++)for(int r=0;r<R36;r++)out[i*R36+r]=cell[i].rx33[r];}
extern "C" void profiles36(float* out){for(int i=0;i<N;i++){auto& b=cell[i];for(int c=0;c<C;c++)for(int k=0;k<G;k++)*out++=b.individual[c][k];for(int r=0;r<R36;r++)*out++=b.expr33[r];for(int r=0;r<R36;r++)*out++=b.kd33[r];}}

// V37 graph-weight migration: all contacts checked before replacing; preserve
// registered link metadata and V34 eligibility machinery. Dynamic state is not
// migrated by this API. It is intended for a fresh, identically laid-out graph.
extern "C" int restore_graph37(int n,const int* p,const float* w){
 if(fgroups<2||n<0||n>5000000||!p||!w||fen.size()!=flinks.size())return -1;
 std::vector<std::vector<F27Edge>> fresh(N);
 for(int k=0;k<n;k++){
  int dst=p[5*k],src=p[5*k+1],l=p[5*k+2],d=p[5*k+3],ex=p[5*k+4];
  if(dst<foffset||src<foffset||dst>=foffset+fgroups*S27||src>=foffset+fgroups*S27||l<0||l>=int(flinks.size())||d<1||d>=Q||ex<0||ex>1||(src%5!=0)!=bool(ex)||(dst%5==0&&!ex)||!std::isfinite(w[k])||w[k]<0||w[k]>3)return -2;
  F27Edge z{};make_syn(z.s,src,dst,l,false);z.s.comp=0;z.s.exc=ex;z.s.w=w[k];z.s.d=d;z.s.last=t;z.link=l;fresh[dst].push_back(z);
 }
 fedges.swap(fresh);return 0;
}
extern "C" void local_topology37(int limit,int* p){if(limit<0||limit>N)return;for(int i=0;i<limit;i++)for(int k=0;k<LR;k++){const auto &s=loc[size_t(i)*LR+k];*p++=s.pre;*p++=s.d;*p++=s.comp;*p++=s.exc;}}

extern "C" int configure_chem37(int enabled){if(N<=0||enabled<0||enabled>1)return -1;chem37=enabled;if(chem37)init_cycle37();return 0;}
extern "C" int configure_clamp37(int isolated,float leak,float cm){if(N<=0||isolated<0||isolated>1||!std::isfinite(leak)||!std::isfinite(cm)||leak<-100||leak>-45||cm<.2||cm>12)return -1;isolated37=isolated;leak_rev37=leak;cap_mult37=cm;return 0;}
extern "C" int pools_audit37(double* out){if(!chem37)return -1;for(int k=0;k<2;k++){double v=0,c=0,f=0,a=0,g=0,r=0,u=0,z=0,m=1e9;for(int i=0;i<N;i++)if((cell[i].type<4?0:1)==k){v+=ves37[i];c+=cyto37[i];m=std::min(m,std::min(ves37[i],cyto37[i]));}for(auto &p:pool37){f+=p.free[k];a+=p.astro[k];g+=p.gln[k];r+=p.release[k];u+=p.uptake[k];z+=p.recycle[k];m=std::min(m,std::min(p.free[k],std::min(p.astro[k],p.gln[k])));}double* q=out+k*10;q[0]=v;q[1]=c;q[2]=f;q[3]=a;q[4]=g;q[5]=v+c+f+a+g;q[6]=r;q[7]=u;q[8]=z;q[9]=m;}return 0;}
extern "C" int zones_audit37(double* out){if(!chem37)return -1;for(int j=0;j<Z;j++)for(int k=0;k<2;k++)*out++=pool37[j].free[k]/100.;return 0;}

// Native continuation for the active V34/V35/V37 F27 engine only. Companion
// to save_state/load_state. Trusted matching-ABI snapshots; verify outer hashes
// before loading. Non-F27 extension states are deliberately rejected.
namespace {
struct GraphState37 {uint64_t magic;uint32_t n,topo,time,groups,offset,links,edges,cell_bytes,syn_bytes,edge_bytes,reflects,bio,enabled,fast;int32_t auto_link;float auto_decay,gaba,tr,tu,nmda,gabab,scale;};
bool graph_only37(){return fgroups>0&&chain_syn.empty()&&msyn.empty()&&csyn.empty()&&ledges.empty()&&ued.empty()&&!rec29_on;} // bank31 companion checkpoint required
template<class T>bool wr37(FILE* f,const std::vector<T>& x){uint64_t n=x.size();return fwrite(&n,sizeof(n),1,f)==1&&write_vec(f,x);}
template<class T>bool rd37(FILE* f,std::vector<T>& x,size_t limit){uint64_t n=0;if(fread(&n,sizeof(n),1,f)!=1||n>limit)return false;x.resize(n);return read_vec(f,x);}
bool same_reflect37(const Reflect34& a,const Reflect34& b){return a.motor==b.motor&&a.hip==b.hip&&a.forward==b.forward&&a.reverse==b.reverse&&a.explore==b.explore&&a.cortex==b.cortex;}
}
extern "C" int save_graph37(const char* path){
 if(!graph_only37()||flinks.size()!=fen.size())return -1;
 FILE* f=fopen(path,"wb");if(!f)return -2;
 GraphState37 h{};h.magic=0x42494f3337475241ULL;h.n=N;h.topo=seed;h.time=t;h.groups=fgroups;h.offset=foffset;h.links=flinks.size();h.edges=f27_contacts();h.cell_bytes=sizeof(Cell);h.syn_bytes=sizeof(Syn);h.edge_bytes=sizeof(F27Edge);h.reflects=reflect34.size();h.bio=bio36;h.enabled=fon;h.fast=lexical_fast;h.auto_link=auto_link36;h.auto_decay=auto_decay36;h.gaba=gaba36;h.tr=lex_tau_r;h.tu=lex_tau_u;h.nmda=lex_nmda;h.gabab=lex_gabab;h.scale=lex_scale;
 bool ok=fwrite(&h,sizeof(h),1,f)==1&&wr37(f,ionic_limits)&&wr37(f,fen)&&wr37(f,reflect34)&&wr37(f,real34)&&wr37(f,pred34)&&wr37(f,goal34)&&wr37(f,err34);
 for(auto &p:flinks){int meta[3]={p.n,p.delay,p.pending30};ok=ok&&fwrite(meta,sizeof(int),3,f)==3&&wr37(f,p.src)&&wr37(f,p.dst)&&wr37(f,p.x)&&wr37(f,p.y)&&wr37(f,p.xy)&&wr37(f,p.trace30);}
 for(auto &r:fedges)ok=ok&&wr37(f,r);
 if(fclose(f))ok=false;return ok?0:-3;
}
extern "C" int load_graph37(const char* path){
 if(!graph_only37())return -1;FILE* f=fopen(path,"rb");if(!f)return -2;
 GraphState37 h{};bool ok=fread(&h,sizeof(h),1,f)==1&&h.magic==0x42494f3337475241ULL&&h.n==uint32_t(N)&&h.topo==uint32_t(seed)&&h.time==t&&h.groups==uint32_t(fgroups)&&h.offset==uint32_t(foffset)&&h.links==flinks.size()&&h.edges<=5000000&&h.reflects==reflect34.size()&&h.cell_bytes==sizeof(Cell)&&h.syn_bytes==sizeof(Syn)&&h.edge_bytes==sizeof(F27Edge)&&h.bio<=2&&h.enabled<=1&&h.fast<=1&&h.auto_link>=-1&&h.auto_link<int(h.links)&&h.auto_decay>0&&h.auto_decay<=1&&h.gaba>=0&&h.gaba<=1&&h.tr>0&&h.tu>0&&h.nmda>=0&&h.gabab>=0&&h.scale>0;
 if(!ok){fclose(f);return -3;}
 std::vector<uint64_t> lim;std::vector<uint8_t> en;std::vector<Reflect34> ref;std::vector<int> re,pr,go,er;
 ok=rd37(f,lim,N)&&lim.size()==size_t(N)&&rd37(f,en,h.links)&&en.size()==h.links&&rd37(f,ref,h.reflects)&&ref.size()==h.reflects&&rd37(f,re,512)&&rd37(f,pr,512)&&rd37(f,go,512)&&rd37(f,er,512)&&re==real34&&pr==pred34&&go==goal34&&er==err34;
 for(auto x:en)ok=ok&&x<=1;for(size_t k=0;k<ref.size();k++)ok=ok&&same_reflect37(ref[k],reflect34[k])&&std::isfinite(ref[k].elig)&&ref[k].elig>=0&&ref[k].elig<=1;
 auto links=flinks;
 for(size_t k=0;ok&&k<links.size();k++){auto &p=links[k];auto &old=flinks[k];int m[3]={};ok=fread(m,sizeof(int),3,f)==3&&m[0]>=0&&m[1]==old.delay&&(m[2]==0||m[2]==1)&&rd37(f,p.src,old.src.size())&&p.src==old.src&&rd37(f,p.dst,old.dst.size())&&p.dst==old.dst&&rd37(f,p.x,old.src.size())&&p.x.size()==old.src.size()&&rd37(f,p.y,old.dst.size())&&p.y.size()==old.dst.size()&&rd37(f,p.xy,old.src.size()*old.dst.size())&&p.xy.size()==old.src.size()*old.dst.size()&&rd37(f,p.trace30,old.src.size());p.n=m[0];p.delay=m[1];p.pending30=m[2];for(auto *v:{&p.x,&p.y,&p.xy,&p.trace30})for(float x:*v)ok=ok&&std::isfinite(x);}
 std::vector<std::vector<F27Edge>> edges(N);size_t total=0;
 for(int i=0;ok&&i<N;i++){ok=rd37(f,edges[i],h.edges-total);total+=edges[i].size();for(auto &e:edges[i]){auto &s=e.s;ok=ok&&e.link>=0&&e.link<int(h.links)&&s.pre<uint32_t(N)&&s.d>0&&s.d<Q&&s.comp<C&&s.exc<=1&&s.last<=t&&std::isfinite(s.w)&&s.w>=0&&s.w<=3&&std::isfinite(s.r)&&s.r>=0&&s.r<=1&&std::isfinite(s.u)&&s.u>=0&&s.u<=1&&std::isfinite(s.elig);}}
 ok=ok&&total==h.edges&&fgetc(f)==EOF;fclose(f);if(!ok)return -4;
 ionic_limits.swap(lim);fen.swap(en);reflect34.swap(ref);flinks.swap(links);fedges.swap(edges);bio36=h.bio;fon=h.enabled;lexical_fast=h.fast;auto_link36=h.auto_link;auto_decay36=h.auto_decay;gaba36=h.gaba;lex_tau_r=h.tr;lex_tau_u=h.tu;lex_nmda=h.nmda;lex_gabab=h.gabab;lex_scale=h.scale;return 0;
}

// V38: chemistry continuation companion for the V37 base and F27 state.
// Native snapshots are for trusted, hash-verified, identical ABI binaries.
namespace {
struct ChemState38 { uint64_t magic; uint32_t n,z,topo,time,enabled,isolated,pool_bytes; float leak,cap; };
bool valid_amount38(double x){return std::isfinite(x)&&x>=0;}
}
extern "C" int save_chem38(const char* path){
 if(N<=0)return -1;
 FILE* f=fopen(path,"wb");if(!f)return -2;
 ChemState38 h{};h.magic=0x42494f333843484dULL;h.n=N;h.z=Z;h.topo=seed;h.time=t;h.enabled=chem37;h.isolated=isolated37;h.pool_bytes=sizeof(Pool37);h.leak=leak_rev37;h.cap=cap_mult37;
 bool ok=fwrite(&h,sizeof(h),1,f)==1;
 if(chem37)ok=ok&&pool37.size()==size_t(Z)&&ves37.size()==size_t(N)&&cyto37.size()==size_t(N)&&sp37.size()==size_t(N)&&wr37(f,pool37)&&wr37(f,ves37)&&wr37(f,cyto37)&&wr37(f,sp37);
 if(fclose(f))ok=false;return ok?0:-3;
}
extern "C" int load_chem38(const char* path){
 if(N<=0)return -1;FILE* f=fopen(path,"rb");if(!f)return -2;
 ChemState38 h{};bool ok=fread(&h,sizeof(h),1,f)==1&&h.magic==0x42494f333843484dULL&&h.n==uint32_t(N)&&h.z==uint32_t(Z)&&h.topo==uint32_t(seed)&&h.time==t&&h.enabled<=1&&h.isolated<=1&&h.pool_bytes==sizeof(Pool37)&&std::isfinite(h.leak)&&h.leak>=-100&&h.leak<=-45&&h.cap>=.2&&h.cap<=12&&std::isfinite(h.cap);
 std::vector<Pool37> p;std::vector<double> v,c;std::vector<unsigned> sp;
 if(ok&&h.enabled){ok=rd37(f,p,Z)&&p.size()==size_t(Z)&&rd37(f,v,N)&&v.size()==size_t(N)&&rd37(f,c,N)&&c.size()==size_t(N)&&rd37(f,sp,N)&&sp.size()==size_t(N);
 for(auto &q:p)for(int k=0;k<2;k++)ok=ok&&valid_amount38(q.free[k])&&valid_amount38(q.astro[k])&&valid_amount38(q.gln[k])&&valid_amount38(q.release[k])&&valid_amount38(q.uptake[k])&&valid_amount38(q.recycle[k]);
 for(double x:v)ok=ok&&valid_amount38(x)&&x<=1.000000001;for(double x:c)ok=ok&&valid_amount38(x);for(unsigned x:sp)ok=ok&&x<=t;}
 ok=ok&&fgetc(f)==EOF;fclose(f);if(!ok)return -3;
 pool37.swap(p);ves37.swap(v);cyto37.swap(c);sp37.swap(sp);chem37=h.enabled;isolated37=h.isolated;leak_rev37=h.leak;cap_mult37=h.cap;return 0;
}
// Full reduced chemical state for exact-continuation audit, not merely sums.
extern "C" int audit_chem38(double* cells,double* zones){
 if(!chem37)return -1;for(int i=0;i<N;i++){*cells++=ves37[i];*cells++=cyto37[i];*cells++=double(sp37[i]);}
 for(auto &q:pool37)for(int k=0;k<2;k++){*zones++=q.free[k];*zones++=q.astro[k];*zones++=q.gln[k];*zones++=q.release[k];*zones++=q.uptake[k];*zones++=q.recycle[k];}return 0;
}
