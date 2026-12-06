// Two-compartment Hodgkin-Huxley reservoir. Voltages in mV, time in ms,
// conductances in mS/cm^2, currents in uA/cm^2; unit compartment capacitance.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <omp.h>

namespace {
constexpr int groups=128;
struct Rates {float m,h,n,am,ah,an;};
std::vector<Rates> table;
std::vector<float> v,dend,m,h,n,ge,gi,trace,weight,bias;
std::vector<int> excit,inhib,primary,secondary;
std::vector<unsigned char> fired,next_fired,ever,clipped;
std::vector<float> sensory;
int N,V,steps;
float dt,de,di,decay_trace;
// Three sparse key-to-value pathways, connecting existing cortical cells.
// Other cortical populations keep the ordinary dynamics during each cue.
constexpr int key0=9, value0=26;
std::vector<float> assoc;
std::vector<int> pre_ids;
int key_cue=-1,value_cue=-1;
bool episodic=false;
uint32_t hash32(uint32_t x){
    x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;x^=x>>16;return x;
}
double ratio(double x){return std::abs(x)<1e-7 ? 1.0 : x/(-std::expm1(-x));}
}
extern "C" void init(int count,int vocab,int substeps,float timestep,int seed,int threads){
    N=count;V=vocab;steps=substeps;dt=timestep;
    omp_set_dynamic(0);omp_set_num_threads(threads);
    for(auto p:{&v,&dend,&m,&h,&n,&ge,&gi,&trace,&weight,&bias})p->resize(N);
    for(auto p:{&excit,&inhib,&primary,&secondary})p->resize(N);
    for(auto p:{&fired,&next_fired,&ever,&clipped})p->assign(N,0);
    sensory.assign(N,0);
    int start_v=value0*N/groups,end_v=(value0+3)*N/groups;
    assoc.assign((end_v-start_v)*3,0.f);pre_ids.resize(assoc.size());
    for(int g=value0;g<value0+3;g++){
        int start=g*N/groups,end=(g+1)*N/groups;
        for(int i=start;i<end;i++)for(int k=0;k<3;k++){
            int a=(key0+k)*N/groups,b=(key0+k+1)*N/groups;
            pre_ids[3*(i-start_v)+k]=a+(i-start)%(b-a);
        }
    }
    key_cue=value_cue=-1;episodic=false;
    de=std::exp(-dt/3);di=std::exp(-dt/8);decay_trace=std::exp(-dt/12);
    table.resize(4097);
    for(int j=0;j<=4096;j++){
        double x=-120.+j*.05;
        double a=ratio((x+40)/10),b=4*std::exp(-(x+65)/18),c=.07*std::exp(-(x+65)/20);
        double f=1/(1+std::exp(-(x+35)/10)),g=.1*ratio((x+55)/10),k=.125*std::exp(-(x+65)/80);
        table[j]={(float)(a/(a+b)),(float)(c/(c+f)),(float)(g/(g+k)),
                  (float)(-std::expm1(-dt*(a+b))),(float)(-std::expm1(-dt*(c+f))),(float)(-std::expm1(-dt*(g+k)))};
    }
    for(int i=0;i<N;i++){
        uint32_t z=hash32((uint32_t)i+seed);
        int group=(int)(((int64_t)(i+1)*groups-1)/N);
        primary[i]=(z%10<9)?(group%V):(int)(hash32(z+1)%V);
        secondary[i]=(group*11+3)%V;
        excit[i]=5*((i/5+N/5-2071%(N/5))%(N/5))+1+(i%4);
        inhib[i]=5*((i/5+N/5-17%(N/5))%(N/5));
        weight[i]=.12f+.04f*(hash32(z+2)%1024)/1024.f;
        bias[i]=1.5f+3.f*(hash32(z+3)%1024)/1024.f;
    }
}
extern "C" void reset(){
    #pragma omp parallel for
    for(int i=0;i<N;i++){
        v[i]=dend[i]=-65; m[i]=table[1100].m;h[i]=table[1100].h;n[i]=table[1100].n;
        trace[i]=ge[i]=gi[i]=0;fired[i]=next_fired[i]=0;
    }
}
extern "C" void weights(float* target,int restore){
    if(restore)std::copy(target,target+N,weight.begin());
    else std::copy(weight.begin(),weight.end(),target);
}
extern "C" void token(int tok,int train,float* features){
    std::fill(features,features+3*groups,0.f);
    #pragma omp parallel
    {
      #pragma omp for
      for(int i=0;i<N;i++){
          if(episodic){
              int g=(int)(((int64_t)(i+1)*groups-1)/N);
              sensory[i]=((key_cue>=0&&g==key0+key_cue)||(value_cue>=0&&g==value0+value_cue))?80.f:0.f;
          }else sensory[i]=(primary[i]==tok?62.f:0.f)+(secondary[i]==tok?18.f:0.f);
      }
      for(int s=0;s<steps;s++){
        #pragma omp for schedule(static)
        for(int group=0;group<groups;group++){
          int start=(int)((int64_t)group*N/groups),end=(int)((int64_t)(group+1)*N/groups);
          float sumv=0,sumd=0;int spikes=0;
          for(int i=start;i<end;i++){
            float old=v[i],d=dend[i];
            int j=std::clamp((int)((old+120.f)*20.f+.5f),0,4096);
            const auto &r=table[j];
            float M=m[i]+r.am*(r.m-m[i]),H=h[i]+r.ah*(r.h-h[i]),K=n[i]+r.an*(r.n-n[i]);
            m[i]=M;h[i]=H;n[i]=K;
            int pre=excit[i];
            ge[i]=ge[i]*de+fired[pre]*weight[i];gi[i]=gi[i]*di+.24f*fired[inhib[i]];
            if(episodic && group>=value0 && group<value0+3){
                int pos=3*(i-value0*N/groups);
                for(int k=0;k<3;k++)ge[i]+=fired[pre_ids[pos+k]]*assoc[pos+k];
            }
            float ds=(d+dt*(.18f*(-65.f)+.7f*old-78.f*gi[i]+sensory[i]))/(1+dt*(.18f+.7f+ge[i]+gi[i]));
            float gna=120.f*M*M*M*H,gk=36.f*K*K*K*K;
            float vv=(old+dt*(gna*50.f-gk*77.f-.3f*54.387f+.7f*d+bias[i]))/(1+dt*(gna+gk+.3f+.7f));
            if(!(std::isfinite(vv)&&std::isfinite(ds)&&vv>=-120&&vv<=84.8f))clipped[i]=1;
            bool fire=old<0&&vv>=0;next_fired[i]=fire;ever[i]|=fire;
            if(train&&fire)weight[i]=std::min(.40f,weight[i]+.0015f*trace[pre]);
            v[i]=vv;dend[i]=ds;spikes+=fire;
            if(s==steps-1){sumv+=vv;sumd+=ds;}
          }
          features[group]+=float(spikes)/(end-start);
          if(s==steps-1){features[groups+group]=(sumv/(end-start)+65.f)/25.f;features[2*groups+group]=(sumd/(end-start)+65.f)/25.f;}
        }
        #pragma omp for
        for(int i=0;i<N;i++){fired[i]=next_fired[i];trace[i]=trace[i]*decay_trace+fired[i];}
      }
    }
}
extern "C" void counts(int* output){
    output[0]=std::count(ever.begin(),ever.end(),1);output[1]=std::count(clipped.begin(),clipped.end(),1);
}

extern "C" int memory_size(){return (int)assoc.size();}
extern "C" void memory_weights(float* target,int restore){
    if(restore)std::copy(target,target+assoc.size(),assoc.begin());
    else std::copy(assoc.begin(),assoc.end(),target);
}
extern "C" void cue(int key,int val){
    episodic=(key>=0||val>=0||key==-2);key_cue=key;value_cue=val;
}
extern "C" void imprint(const float* observed){
    // Synapse-local pre/post coincidence. A shared write pulse permits
    // decay of previously bound contacts for the active key.
    int first=value0*N/groups, end=(value0+3)*N/groups;
    for(int i=first;i<end;i++){
        int vg=(int)(((int64_t)(i+1)*groups-1)/N)-value0;
        for(int k=0;k<3;k++){
            int pos=3*(i-first)+k;float pre=std::min(1.f,trace[pre_ids[pos]]);
            float post=std::min(1.f,observed[vg])*std::min(1.f,trace[i]);
            assoc[pos]+=pre*(3.8f*post-assoc[pos]);
        }
    }
}
