// Individual HH somata, four dendritic compartments, sparse local synapses.
// Educational research simulator, not a calibrated human cortical model.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <random>
#include <omp.h>
namespace {int N,H; constexpr int K=64; constexpr float dt=.125f;
struct R{float m,h,n,a,b,c;}; std::vector<R> table;
std::vector<float> v,d1,d2,d3,d4,m,h,n,ge,gi,gn,ca,pretrace,activity,w,initial;
std::vector<int> pre,recE,recI;std::vector<uint8_t> fired,next,ever;std::vector<int> invalid;
uint32_t mix(uint32_t x){x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;x^=x>>16;return x;}
double ratio(double x){return std::abs(x)<1e-8?1.:x/-std::expm1(-x);}
}
extern "C" void init(int cells,int seed,int threads){N=cells;H=N/2;omp_set_num_threads(threads);omp_set_dynamic(0);for(auto a:{&v,&d1,&d2,&d3,&d4,&m,&h,&n,&ge,&gi,&gn,&ca,&pretrace,&activity})a->resize(N);fired.resize(N);next.resize(N);ever.assign(N,0);invalid.assign(N,0);pre.resize(H*K);w.resize(H*K);initial.resize(H*K);recE.resize(N);recI.resize(N);table.resize(4097);
for(int j=0;j<4097;j++){double x=-120+j*.05,a=ratio((x+40)/10),b=4*exp(-(x+65)/18),c=.07*exp(-(x+65)/20),d=1/(1+exp(-(x+35)/10)),e=.1*ratio((x+55)/10),f=.125*exp(-(x+65)/80);table[j]={(float)(a/(a+b)),(float)(c/(c+d)),(float)(e/(e+f)),(float)-expm1(-dt*(a+b)),(float)-expm1(-dt*(c+d)),(float)-expm1(-dt*(e+f))};}
#pragma omp parallel for
for(int i=0;i<N;i++){int base=(i/H)*H;recE[i]=base+5*(mix(i+seed+735)% (H/5))+1;recI[i]=base+5*(mix(i+seed+923)%(H/5));if(i>=H){for(int k=0;k<K;k++){int idx=(i-H)*K+k;uint32_t a=mix((uint32_t)idx+seed*137u);pre[idx]=5*(a%(H/5))+(k<K/2?1+(a%4):0);w[idx]=initial[idx]=.005f;}}}}
extern "C" void reset(){auto r=table[1100];
#pragma omp parallel for
for(int i=0;i<N;i++){v[i]=d1[i]=d2[i]=d3[i]=d4[i]=-65;m[i]=r.m;h[i]=r.h;n[i]=r.n;ge[i]=gi[i]=gn[i]=ca[i]=pretrace[i]=activity[i]=0;fired[i]=next[i]=0;}}
// Stimulus inputs are currents derived from continuous sensory patterns; no word IDs.
extern "C" void trial(const float* visual,const float* sound,int steps,int bridge,float* out){reset();
for(int s=0;s<steps;s++){
#pragma omp parallel for schedule(static)
for(int i=0;i<N;i++){
float old=v[i],b=d1[i],c=d2[i],a=d3[i],q=d4[i];int j=std::clamp((int)((old+120)*20+.5f),0,4096);R r=table[j];float M=m[i]+r.a*(r.m-m[i]),HH=h[i]+r.b*(r.h-h[i]),NN=n[i]+r.c*(r.n-n[i]);m[i]=M;h[i]=HH;n[i]=NN;
float e=.025f*fired[recE[i]],inh=.055f*fired[recI[i]];
if(i>=H&&bridge){int base=(i-H)*K;for(int k=0;k<K/2;k++)e+=w[base+k]*fired[pre[base+k]];for(int k=K/2;k<K;k++)inh+=w[base+k]*fired[pre[base+k]];}
ge[i]=.958f*ge[i]+e;gi[i]=.976f*gi[i]+inh;gn[i]=.995f*gn[i]+.12f*e;float nmda=gn[i]/(1.f+.03f*std::max(0.f,-b));
float stim=i<H?visual[i]:sound[i-H];
float gna=120*M*M*M*HH,gk=36*NN*NN*NN*NN;
// Axial coupling is reciprocal on the tree: soma, 2 basal, apical trunk, tuft.
float vv=(old+dt*(gna*50-gk*77-.3f*54.387f+.5f*b+.5f*c+.35f*a-78*gi[i]+stim+1.5f))/(1+dt*(gna+gk+.3f+1.35f+ge[i]+gi[i]));
float gc=.20f*std::clamp((a+45)/30,0.f,1.f);ca[i]=.996f*ca[i]+.004f*std::max(0.f,(a+50)/25);vv-=dt*.25f*ca[i]*(vv+80)/(1+dt*.25f*ca[i]);
d1[i]=(b+dt*(-.15f*65+.5f*old))/(1+dt*(.65f+.35f*ge[i]+nmda));d2[i]=(c+dt*(-.15f*65+.5f*old-78*.2f*gi[i]))/(1+dt*(.65f+.2f*gi[i]));d3[i]=(a+dt*(-.15f*65+.35f*old+.25f*q+110*gc))/(1+dt*(.75f+gc));d4[i]=(q+dt*(-.15f*65+.25f*a))/(1+dt*.4f);
if(!std::isfinite(vv)||vv<-125||vv>100)invalid[i]++;v[i]=vv;uint8_t sp=old<0&&vv>=0;next[i]=sp;ever[i]|=sp;activity[i]+=sp;pretrace[i]=.985f*pretrace[i]+sp;
}
fired.swap(next);
}
#pragma omp parallel for
for(int i=0;i<N;i++)out[i]=activity[i];
}
// Local, attention-gated plasticity; sensory pre-spike counts and auditory
// teacher spike counts (versus no teacher baseline). No class IDs or backprop.
extern "C" void learn(const float* counts,float rate){
#pragma omp parallel for
for(int i=0;i<H;i++){float target=std::min(1.f,counts[H+i]);float err=target-.25f;for(int k=0;k<K;k++){int pos=i*K+k;float preact=std::min(1.f,counts[pre[pos]])-.25f;float sign=k<K/2?1.f:-1.f;w[pos]=std::clamp(w[pos]+rate*sign*err*preact,.0f,1.5f);}}}
extern "C" void save(float* dst){std::copy(w.begin(),w.end(),dst);}
extern "C" void load(const float* src){std::copy(src,src+w.size(),w.begin());}
extern "C" void stats(int* o){o[0]=std::count(ever.begin(),ever.end(),1);o[1]=std::count_if(invalid.begin(),invalid.end(),[](int x){return x>0;});o[2]=0;for(size_t i=0;i<w.size();i++)o[2]+=w[i]!=initial[i];}
