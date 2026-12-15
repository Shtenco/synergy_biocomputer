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
