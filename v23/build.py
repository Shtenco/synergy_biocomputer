from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'deep_v21.cpp').read_text()
needle='\nextern "C" int init('
insert=r'''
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
'''
assert s.count(needle)==1
s=s.replace(needle,'\n'+insert+needle)
s=s.replace('N=cells;H=N/2;Z=N/100;seed=topology;t=0;', 'chain_clear();N=cells;H=N/2;Z=N/100;seed=topology;t=0;')
s=s.replace('if(bridge_on&&i>=H)for(int k=0;k<BR;k++)receive(br[(size_t)(i-H)*BR+k],b,i,hist.data(),learning);','if(bridge_on&&i>=H)for(int k=0;k<BR;k++)receive(br[(size_t)(i-H)*BR+k],b,i,hist.data(),learning);\nchain_receive(i,b);')
# Keep parent checkpoint routines for legacy state, clearly not full V23.
(p/'deep.cpp').write_text(s)
