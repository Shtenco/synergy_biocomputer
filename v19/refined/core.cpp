// Continuous five-compartment HH-inspired research microcircuit.
// All neurons have their own state. Sparse sensory and recurrent contacts.
// Local covariance/competitive plasticity; no class IDs or BPTT.
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <cstdint>
namespace {
int N,D; constexpr int F=32,K=20; constexpr float dt=.125f;
struct Rate{float m,h,n,a,b,c;}; std::vector<Rate> tab;
std::vector<float> v,d1,d2,d3,d4,m,h,n,ge,gi,gn,ca,tr,slow,avg,home,sw,rw,drive,spc;
std::vector<int> si,ri; std::vector<uint8_t> sp,nsp,ever;
int bad=0; double ratio(double x){return std::abs(x)<1e-8?1.:x/-std::expm1(-x);}
}
extern "C" void init(int cells,int dim,int seed){N=cells;D=dim;bad=0;std::mt19937 g(seed);std::uniform_real_distribution<float> u(.5f,1.5f);std::uniform_int_distribution<int> inp(0,D-1),exc(0,N-1),inh(0,N/5-1);
for(auto x:{&v,&d1,&d2,&d3,&d4,&m,&h,&n,&ge,&gi,&gn,&ca,&tr,&slow,&avg,&home,&drive,&spc})x->assign(N,0);sp.assign(N,0);nsp=sp;ever=sp;si.resize(N*F);sw.resize(N*F);ri.resize(N*K);rw.resize(N*K);
for(int i=0;i<N;i++){float sum=0;for(int j=0;j<F;j++){int k=i*F+j;si[k]=(i%3==0?int(g()%192):i%3==1?192+int(g()%64):(j<8?256+int(g()%6):inp(g)));sw[k]=u(g);sum+=sw[k];}for(int j=0;j<F;j++)sw[i*F+j]/=sum;
for(int j=0;j<K;j++){int p=j<16?exc(g):5*inh(g);while(j<16&&(p%5==0||p==i))p=exc(g);ri[i*K+j]=p;rw[i*K+j]=j<16?.085f:.23f;}home[i]=0;avg[i]=.12f;}
tab.resize(4097);for(int j=0;j<4097;j++){double x=-120+j*.05,a=ratio((x+40)/10),b=4*exp(-(x+65)/18),c=.07*exp(-(x+65)/20),dd=1/(1+exp(-(x+35)/10)),e=.1*ratio((x+55)/10),f=.125*exp(-(x+65)/80);tab[j]={(float)(a/(a+b)),(float)(c/(c+dd)),(float)(e/(e+f)),(float)-expm1(-dt*(a+b)),(float)-expm1(-dt*(c+dd)),(float)-expm1(-dt*(e+f))};}}
extern "C" void reset(){Rate r=tab[1100];for(int i=0;i<N;i++){v[i]=d1[i]=d2[i]=d3[i]=d4[i]=-65;m[i]=r.m;h[i]=r.h;n[i]=r.n;ge[i]=gi[i]=gn[i]=ca[i]=tr[i]=slow[i]=0;sp[i]=nsp[i]=0;}}
extern "C" void advance(const float* x,int steps,int plastic,float* out){
for(int i=0;i<N;i++){float q=0;for(int k=0;k<F;k++)q+=sw[i*F+k]*x[si[i*F+k]];drive[i]=std::clamp((i%3==1?380.f:290.f)*q+home[i]-4.f,0.f,160.f);spc[i]=0;}
for(int t=0;t<steps;t++){
for(int i=0;i<N;i++){float e=0,g=0;for(int k=0;k<K;k++){int z=i*K+k;float s=sp[ri[z]];if(k<16)e+=rw[z]*s;else g+=rw[z]*s;}ge[i]=.958f*ge[i]+e;gi[i]=.976f*gi[i]+g;gn[i]=.995f*gn[i]+.12f*e;
float old=v[i],b=d1[i],c=d2[i],a=d3[i],q=d4[i];auto r=tab[std::clamp((int)((old+120)*20+.5f),0,4096)];m[i]+=r.a*(r.m-m[i]);h[i]+=r.b*(r.h-h[i]);n[i]+=r.c*(r.n-n[i]);float gna=120*m[i]*m[i]*m[i]*h[i],gk=36*n[i]*n[i]*n[i]*n[i];float nmda=gn[i]/(1.f+.03f*std::max(0.f,-b));
float vv=(old+dt*(gna*50-gk*77-.3f*54.387f+.5f*b+.5f*c+.35f*a-78*gi[i]+drive[i]+1.5f))/(1+dt*(gna+gk+.3f+1.35f+ge[i]+gi[i]));float gc=.20f*std::clamp((a+45)/30,0.f,1.f);ca[i]=.996f*ca[i]+.004f*std::max(0.f,(a+50)/25);vv-=dt*.25f*ca[i]*(vv+80)/(1+dt*.25f*ca[i]);
d1[i]=(b+dt*(-.15f*65+.5f*old))/(1+dt*(.65f+.35f*ge[i]+nmda));d2[i]=(c+dt*(-.15f*65+.5f*old-78*.2f*gi[i]))/(1+dt*(.65f+.2f*gi[i]));d3[i]=(a+dt*(-.15f*65+.35f*old+.25f*q+110*gc))/(1+dt*(.75f+gc));d4[i]=(q+dt*(-.15f*65+.25f*a))/(1+dt*.4f);if(!std::isfinite(vv)||vv<-125||vv>100)bad++;v[i]=vv;uint8_t f=old<0&&vv>=0;nsp[i]=f;spc[i]+=f;ever[i]|=f;
if(plastic){for(int k=0;k<16;k++){int z=i*K+k,p=ri[z];rw[z]=std::clamp(rw[z]+.0012f*(f*tr[p]*(.4f-rw[z])-sp[p]*tr[i]*rw[z]),.01f,.4f);}}}
for(int i=0;i<N;i++)tr[i]=.97f*tr[i]+nsp[i];sp.swap(nsp);}
for(int i=0;i<N;i++){float post=std::min(1.f,spc[i]);slow[i]=.82f*slow[i]+.18f*post;out[i]=post;out[N+i]=std::clamp((v[i]+65)/50,-1.f,2.f);out[2*N+i]=slow[i];
if(plastic){avg[i]=.995f*avg[i]+.005f*post;home[i]=std::clamp(home[i]+.025f*(.20f-avg[i]),-20.f,20.f);float total=0;for(int k=0;k<F;k++){int z=i*F+k;sw[z]=std::max(.0002f,sw[z]+.025f*post*(x[si[z]]-drive[i]/(i%3==1?380.f:290.f))*sw[z]);total+=sw[z];}for(int k=0;k<F;k++)sw[i*F+k]/=total;}}
}
extern "C" int size(){return N*(F+K+2);}
extern "C" void weights(float* p,int load){if(load){std::copy(p,p+N*F,sw.begin());p+=N*F;std::copy(p,p+N*K,rw.begin());p+=N*K;std::copy(p,p+N,home.begin());p+=N;std::copy(p,p+N,avg.begin());}else{p=std::copy(sw.begin(),sw.end(),p);p=std::copy(rw.begin(),rw.end(),p);p=std::copy(home.begin(),home.end(),p);std::copy(avg.begin(),avg.end(),p);}}
extern "C" void stats(int* a){a[0]=std::count(ever.begin(),ever.end(),1);a[1]=bad;}
