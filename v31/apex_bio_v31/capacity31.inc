// V31 independently plastic second bank. One new scalar conductance per old
// contact slot (including configured legacy extensions), no copied weights.
// Old contacts are not resized or remapped. New bank is opt-in; frozen old
// learning in capacity tests. Approximate activity-window plasticity.
namespace {
std::vector<Syn> bank31;std::vector<size_t> starts31;bool enabled31=false;uint64_t parent_slots31=0,updates31=0;
void clear31(){bank31.clear();starts31.clear();enabled31=false;parent_slots31=updates31=0;}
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
