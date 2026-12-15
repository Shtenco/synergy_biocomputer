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
struct Cell {Comp c[C]; float atp,pre,post,rate,home,spikes,load,kout; int type,zone,gap;};
struct Syn {uint32_t pre;float w,r,u,elig;uint32_t last;uint8_t d,comp,exc,pad;};
struct Zone {float f[F],ko,glia,km,hcn,girk,release,plastic,direct,coag,camod;};
int N,H,Z,seed;uint32_t t;int bridge_on=1;bool chem_on=true;std::vector<Gate> tab;std::vector<Cell> cell;std::vector<Syn> loc,br;std::vector<Zone> zone;std::vector<uint8_t> hist,ever;std::vector<float> stim,prev_soma,prev_pre;std::vector<float> decayR,decayU,decayE;
std::vector<uint64_t> arrivals,releases,bad,changed;std::vector<double> relsum;std::vector<float> minv,maxv;
uint32_t mix(uint32_t x){x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;x^=x>>16;return x;}
float sig(float x){return 1.f/(1.f+std::exp(-x));}float cl(float x,float a,float b){return std::clamp(x,a,b);}float sq(float x){return x*x;}float fourth(float x){return sq(sq(x));}
float occ(float x,float k){return x/(x+k);}
void modulate(Zone &z){float f[F];for(int k=0;k<F;k++)f[k]=occ(z.f[k],.35f)-occ(base[k],.35f);
// Reduced effects from V1 receptor pathways, not individual receptor kinetics.
z.km=cl(1-.65f*f[0]-.4f*f[2]-.35f*f[3]-.3f*f[4]-.4f*f[14]-.35f*f[17],.2f,2.f);
z.hcn=cl(1+.5f*f[2]+.3f*f[10],.2f,2.f);z.girk=cl(.018f*f[1]+.025f*f[3]+.02f*f[6]+.022f*f[9]+.03f*f[13]+.018f*f[21],0,.15f);
z.release=cl(1-.45f*f[0]-.45f*f[2]-.3f*f[4]-.6f*f[6]-.7f*f[7]-.4f*f[11]-.25f*f[20],.05f,1.8f);z.plastic=cl(.25f+.8f*f[1]+.35f*f[8],0,1.5f);
z.direct=cl(.02f*f[0]+.03f*f[5]+.02f*f[3]+.003f*f[19]+.03f*f[20],0,.1f);z.coag=cl(.8f+.7f*f[18]+.3f*f[19],.1f,1.2f);z.camod=cl(1+.25f*f[15]+.2f*f[16],.25f,3.f);}
void make_syn(Syn &s,int p,int i,int k,bool legacy){uint32_t a=mix(uint32_t(i)*1619u+uint32_t(k)*137u+seed*23u);s.pre=p;s.exc=(p%5!=0);s.d=1+a%(Q-1);s.comp=s.exc?2+a%6:((p/5)%4==0?0:2+a%6);s.w=legacy?.005f:(s.exc?.09f:.18f);s.r=1;s.u=0;s.elig=0;s.last=0;}
void reset_comp(Comp &c){c.v=-68;c.na=12;c.ki=140;c.cl=7;c.ca=.05f;c.revNa=26.73f*logf(145.f/12);c.revK=26.73f*logf(3.5f/140);c.revCl=26.73f*logf(7.f/130);c.revCa=13.365f*logf(2000.f/.05f);auto &g=tab[520];for(int k=0;k<G;k++)c.g[k]=g.inf[k];for(float &x:c.s)x=0;}
void receive(Syn &s,Cell &b,int i,const uint8_t *ring,bool learn){if(!ring[((t+Q-s.d)%Q)*N+s.pre])return;arrivals[i]++;uint32_t elapsed=std::min(t-s.last,uint32_t(decayR.size()-1));float U=s.exc?.25f:.42f;
if(chem_on){s.r=1-(1-s.r)*decayR[elapsed];s.u=s.u*decayU[elapsed];s.u+=U*(1-s.u);}else{s.r=1;s.u=U;}
float amp=cl(s.u*(chem_on?zone[b.zone].release:1.f),0,.98f)*s.r;s.r-=amp;s.last=t;relsum[i]+=amp;releases[i]+=amp>0;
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

extern "C" int init(int cells,int topology,int threads){if(cells<100||cells%100||threads<1)return -1;chain_clear();multi_clear();concept_clear();N=cells;H=N/2;Z=N/100;seed=topology;t=0;omp_set_dynamic(0);omp_set_num_threads(threads);tab.resize(2001);for(int i=0;i<=2000;i++){float v=-120+i*.1f;float *g=tab[i].inf,*a=tab[i].a;float inf[G]={sig((v+35)/7.8f),sig(-(v+55)/7),sig((v+35)/10),sig((v+52)/5),sig((v+50)/11),sig(-(v+75)/7),sig((v+35)/10),sig(-(v+82)/7),sig((v+20)/7),sig((v+57)/6),sig(-(v+77)/5)};auto ga=[v](float c,float w){return expf(-sq((v-c)/w));};float ts[G]={.065f+.16f*ga(-40,20),.5f+4.5f*sig(-(v+40)/8),.65f+2.3f*ga(-40,30),.4f+ga(-45,25),.7f+1.3f*ga(-50,22),12+20*ga(-65,20),25+60*ga(-45,25),30+180*ga(-80,30),1.5f+3*ga(-30,20),2+5*ga(-60,25),15+30*ga(-70,25)};for(int k=0;k<G;k++){g[k]=inf[k];a[k]=-expm1f(-DT/ts[k]);}}
decayR.resize(30001);decayU.resize(30001);decayE.resize(30001);for(int i=0;i<30001;i++){decayR[i]=expf(-i*DT/400);decayU[i]=expf(-i*DT/70);decayE[i]=expf(-i*DT/1000);}
cell.resize(N);loc.resize((size_t)N*LR);br.resize((size_t)H*BR);zone.resize(Z);hist.assign((size_t)Q*N,0);ever.assign(N,0);arrivals.assign(N,0);releases.assign(N,0);relsum.assign(N,0);bad.assign(N,0);changed.assign(N,0);minv.assign(N,1e6f);maxv.assign(N,-1e6f);
prev_soma.assign(N,-68);prev_pre.assign(N,0);
for(auto &z:zone){for(int k=0;k<F;k++)z.f[k]=base[k];z.ko=3.5f;z.glia=.1f;modulate(z);}
#pragma omp parallel for
for(int i=0;i<N;i++){auto &b=cell[i];b.zone=i/100;uint32_t a=mix(i+seed);b.type=i%5?int(a%4):4+int(a%4);b.gap=-1;if(i%5==0){int x=i/5;b.gap=(x%2?i-5:i+5);if(b.gap<0||b.gap>=N)b.gap=-1;}b.atp=1;b.pre=b.post=b.rate=b.home=b.spikes=b.load=b.kout=0;for(auto &c:b.c)reset_comp(c);
for(int k=0;k<LR;k++){uint32_t a=mix(i*137u+k*31u+seed*17u);int start=i/100*100;int p;if(k<12)p=start+5*(a%20)+1+(a%4);else p=start+5*(a%20);if(k%4==0){int base=(i/H)*H;p=base+5*(a%(H/5))+(k<12?1+a%4:0);}if(p==i)p=start+((p-start+5)%100);make_syn(loc[(size_t)i*LR+k],p,i,k,false);}
if(i>=H)for(int k=0;k<BR;k++){size_t idx=(size_t)(i-H)*BR+k;uint32_t a=mix((uint32_t)idx+seed*137u);int p=5*(a%(H/5))+(k<BR/2?1+(a%4):0);make_syn(br[idx],p,i,k,true);}}
return 0;}
extern "C" void configure(int bridge,int chemistry){bridge_on=bridge;chem_on=chemistry;}
extern "C" void load_bridge(const float* w){for(size_t i=0;i<br.size();i++)br[i].w=w[i];}
extern "C" void save_bridge(float* w){for(size_t i=0;i<br.size();i++)w[i]=br[i].w;}
extern "C" void learn_bridge(const float *count,float lr){
#pragma omp parallel for
for(int i=H;i<N;i++){float err=std::min(1.f,count[i])-.25f;for(int k=0;k<BR;k++){auto &s=br[(size_t)(i-H)*BR+k];float pre=std::min(1.f,count[s.pre])-.25f;float old=s.w;s.w=cl(old+lr*(s.exc?1.f:-1.f)*err*pre,0.f,1.5f);changed[i]+=s.w!=old;}}}
extern "C" void advance(const float* visual,const float* sound,int steps,int learning,float reward,float *out){
// Continuous membrane, ionic, synaptic and glial states across calls.
#pragma omp parallel for
for(int i=0;i<N;i++)cell[i].spikes=0;
for(int step=0;step<steps;step++,t++){
// Gather from immutable past ring, then publish all next spikes after barrier.
#pragma omp parallel for schedule(static)
for(int i=0;i<N;i++){
auto &b=cell[i];auto &z=zone[b.zone];float oldais=b.c[1].v;float gap=0;if(b.gap>=0)gap=.025f*(prev_soma[b.gap]-prev_soma[i]);
for(auto &c:b.c){c.s[0]*=.967216f;c.s[1]*=.998668f;c.s[2]*=.991701f;c.s[3]*=.987578f;c.s[4]*=.999334f;}
for(int k=0;k<LR;k++)receive(loc[(size_t)i*LR+k],b,i,hist.data(),learning);
if(bridge_on&&i>=H)for(int k=0;k<BR;k++)receive(br[(size_t)(i-H)*BR+k],b,i,hist.data(),learning);
chain_receive(i,b);multi_receive(i,b);concept_receive(i,b);
float diag[C],rhs[C],naI[C],kI[C],clI[C],caI[C],pump[C];float cost=0;
for(int c=0;c<C;c++){auto &a=b.c[c];float v=a.v;auto &gt=tab[std::clamp(int((v+120)*10+.5f),0,2000)];for(int k=0;k<G;k++)a.g[k]+=(gt.inf[k]-a.g[k])*gt.a[k]*(b.type==4&&(k==1||k==2)?1.25f:1.f);auto *g=a.g;auto *d=dens[c];float ex=b.type<4?1.f:(b.type==4?1.1f:.8f);float na=(d[0]*g[0]*g[0]*g[0]*g[1]+d[1]*g[3])*ex;float potassium=d[2]*fourth(g[2])*(b.type==4?1.5f:1.f)+d[3]*g[4]*g[4]*g[4]*g[5]+d[4]*g[6]*z.km*(b.type==4?.35f:1.f)+d[8]*sq(a.ca)/(sq(a.ca)+.1225f)+d[9]*a.ca/(a.ca+1.5f)*g[8];float hc=d[5]*g[7]*z.hcn;float calcium=(d[6]*sq(g[8])+d[7]*sq(g[9])*g[10])*z.camod;float nmda=a.s[1]/(1+.28f*expf(cl(-.062f*v,-8,8)))*z.coag;float gc=calcium+.08f*nmda;float e=a.s[0]+a.s[2]+.92f*nmda+z.direct;float inh=a.s[3];potassium+=a.s[4]+z.girk;float leak=d[10];pump[c]=chem_on?.06f*b.atp*(a.na/12)*(a.na/12)/(.5f+sq(a.na/12))*z.ko/(z.ko+2):0;float I=(c==0?(i<H?visual[i]:sound[i-H]):0);if(c==0)I+=b.home+gap;diag[c]=cap[c]/DT+na+potassium+hc+gc+e+inh+leak;rhs[c]=cap[c]*v/DT+na*a.revNa+potassium*a.revK-34*hc+gc*a.revCa+inh*a.revCl-69*leak-pump[c]+I;
naI[c]=na*(v-a.revNa)+.65f*e*v+.5f*hc*(v+34);kI[c]=potassium*(v-a.revK)+.35f*e*v+.5f*hc*(v+34);clI[c]=inh*(v-a.revCl);caI[c]=gc*(v-a.revCa);cost+=pump[c];}
for(int c=1;c<C;c++){diag[c]+=ax[c];diag[parent[c]]+=ax[c];}
for(int c=C-1;c>0;c--){float r=ax[c]/diag[c];diag[parent[c]]-=ax[c]*r;rhs[parent[c]]+=r*rhs[c];}rhs[0]/=diag[0];for(int c=1;c<C;c++)rhs[c]=(rhs[c]+ax[c]*rhs[parent[c]])/diag[c];
for(int c=0;c<C;c++){auto &a=b.c[c];a.v=rhs[c];if(!std::isfinite(a.v)||a.v<-150||a.v>150)bad[i]++;minv[i]=std::min(minv[i],a.v);maxv[i]=std::max(maxv[i],a.v);if(chem_on){float k=.00006f/cap[c];a.na=cl(a.na+DT*(-k*(naI[c]+3*pump[c])+(12-a.na)/5000),5,45);a.ki=cl(a.ki+DT*(-k*(kI[c]-2*pump[c])+(140-a.ki)/5000),100,155);a.cl=cl(a.cl+DT*(k*clI[c]+(7-a.cl)/1500),3,25);a.ca=cl(a.ca+DT*(-.0015f*caI[c]+(.05f-a.ca)/80),.005f,30);b.kout+=DT*k*(kI[c]-2*pump[c]);if(t%10==0){a.revNa=26.73f*logf(145/a.na);a.revK=26.73f*logf(z.ko/a.ki);a.revCl=26.73f*logf(a.cl/130);a.revCa=13.365f*logf(2000/a.ca);}}}
if(chem_on)b.atp=cl(b.atp+DT*((1-b.atp)/2000-.000002f*cost),.1f,1.f);
uint8_t spike=oldais<-15&&b.c[1].v>=-15;hist[(t%Q)*N+i]=spike;b.spikes+=spike;ever[i]|=spike;b.post=b.post*.996008f+spike;b.pre=b.pre*.995012f+spike;b.rate=b.rate*.999f+.001f*spike;b.load=b.load*.999f+.001f*spike;
if(learning&&spike){for(int k=0;k<LR;k++){auto &s=loc[(size_t)i*LR+k];if(s.exc){s.elig=cl(s.elig+.01f*prev_pre[s.pre],-.2f,.2f);}}}
}
// Snapshot gap junction voltages and pre-spike traces only after all cells advance.
#pragma omp parallel for
for(int i=0;i<N;i++){prev_soma[i]=cell[i].c[0].v;prev_pre[i]=cell[i].pre;}
// Slow extracellular chemistry and modulatory update on disjoint zones.
if(t%10==0){
#pragma omp parallel for
for(int j=0;j<Z;j++){auto &z=zone[j];float activity=0,kout=0,ca=0;for(int i=j*100;i<(j+1)*100;i++){activity+=cell[i].load;kout+=cell[i].kout;cell[i].kout=0;ca+=cell[i].c[0].ca;}activity/=100;ca/=100;kout/=100;if(chem_on){z.glia=cl(z.glia+.01f*(activity+std::max(0.f,z.ko-3.5f)-z.glia),0,2);z.ko=cl(z.ko+kout*.02f-.005f*(z.ko-3.5f)*(1+z.glia),2.5f,8);for(int k=0;k<F;k++)z.f[k]+=(base[k]-z.f[k])/tau[k];z.f[20]+=activity*.01f;z.f[21]+=activity*.003f;z.f[5]+=activity*.005f;z.f[7]+=std::max(0.f,ca-.05f)*.0004f;z.f[8]+=ca*.0001f;z.f[6]+=z.glia*.0003f;z.f[20]=std::max(0.f,z.f[20]-.02f*z.glia*z.f[20]);z.f[1]=cl(z.f[1]+.01f*reward,0,1);modulate(z);}}
if(learning){
#pragma omp parallel for
for(int i=0;i<N;i++){auto &b=cell[i];b.home=cl(b.home+.02f*(.005f-b.rate),-10,10);for(int k=0;k<LR;k++){auto &s=loc[(size_t)i*LR+k];if(s.exc){float old=s.w;s.w=cl(s.w+.002f*(reward+zone[b.zone].plastic)*s.elig,.005f,1.5f);changed[i]+=s.w!=old;s.elig*=.999f;}}}}
}
}
#pragma omp parallel for
for(int i=0;i<N;i++)out[i]=cell[i].spikes;}
extern "C" void summary(double* o){for(int k=0;k<16;k++)o[k]=0;o[0]=N;o[1]=t*DT;o[2]=1e9;o[3]=-1e9;o[4]=1e9;o[5]=0;o[6]=1e9;o[7]=1e9;o[8]=0;for(int i=0;i<N;i++){o[2]=std::min(o[2],(double)minv[i]);o[3]=std::max(o[3],(double)maxv[i]);o[9]+=ever[i];o[10]+=bad[i];o[11]+=arrivals[i];o[12]+=relsum[i];o[13]+=changed[i];o[14]+=cell[i].spikes;o[6]=std::min(o[6],(double)cell[i].atp);for(auto &c:cell[i].c){o[4]=std::min(o[4],(double)c.ca);o[5]=std::max(o[5],(double)c.ca);}}for(auto &z:zone){o[7]=std::min(o[7],(double)z.ko);o[8]=std::max(o[8],(double)z.ko);o[15]+=z.glia/Z;}}

extern "C" void local_weights(float* w,int load){for(size_t i=0;i<loc.size();i++){if(load)loc[i].w=w[i];else w[i]=loc[i].w;}}
extern "C" void soma(float* w){for(int i=0;i<N;i++)w[i]=cell[i].c[0].v;}
// Diagnostic reset for independent probe episodes only. Weights and homeostasis retained.
extern "C" void reset_probe(){std::fill(hist.begin(),hist.end(),0);for(auto &z:zone){for(int k=0;k<F;k++)z.f[k]=base[k];z.ko=3.5f;z.glia=.1f;modulate(z);}
#pragma omp parallel for
for(int i=0;i<N;i++){auto &b=cell[i];b.atp=1;b.pre=b.post=b.rate=b.spikes=b.load=b.kout=0;prev_soma[i]=-68;prev_pre[i]=0;for(auto &c:b.c)reset_comp(c);for(int k=0;k<LR;k++){auto &s=loc[(size_t)i*LR+k];s.r=1;s.u=0;s.elig=0;s.last=t;}if(i>=H)for(int k=0;k<BR;k++){auto &s=br[(size_t)(i-H)*BR+k];s.r=1;s.u=0;s.elig=0;s.last=t;}}}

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
