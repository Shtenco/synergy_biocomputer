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
