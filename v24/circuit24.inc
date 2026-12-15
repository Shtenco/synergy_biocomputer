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
