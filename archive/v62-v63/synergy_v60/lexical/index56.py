"""Exact incoming-event indexing only; no changes to membrane, chemistry or learning equations."""
from pathlib import Path
s=Path('engine/deep_v55.cpp').read_text()
def sub(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
sub('std::vector<uint64_t> arrivals,releases,bad,changed;', 'bool index56_ready=false;\nstd::vector<uint64_t> arrivals,releases,bad,changed;')
sub('void clear31(){bank31.clear();','void clear31(){index56_ready=false;bank31.clear();')
sub('extern "C" int load_state(const char* path){','extern "C" int load_state(const char* path){\n index56_ready=false;')
sub('extern "C" int bank31_load(const char* path){','extern "C" int bank31_load(const char* path){\n index56_ready=false;')
key='extern "C" void advance(const float* visual,const float* sound,int steps,int learning,float reward,float *out){'
sub(key,'''namespace {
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
 pending56.clear();pending56.resize(N);touched56.clear();index56_ready=true;
}
void prepare56(){
 if(!index56_ready)build56();
 for(uint32_t i:touched56)pending56[i].clear();touched56.clear();
 for(int d=1;d<Q;d++){
  const uint8_t* ring=hist.data()+size_t((t+Q-d)%Q)*N;
  size_t base=size_t(d)*N;
  for(int p=0;p<N;p++)if(ring[p])for(size_t k=offset56[base+p];k<offset56[base+p+1];k++){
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
'''+key)
sub('for(int step=0;step<steps;step++,t++){\n// Gather', 'for(int step=0;step<steps;step++,t++){\nprepare56();\n// Gather')
sub('if(!isolated37)for(int k=0;k<LR;k++)receive(loc[(size_t)i*LR+k],b,i,hist.data(),learning);\nif(!isolated37&&bridge_on&&i>=H)for(int k=0;k<BR;k++)receive(br[(size_t)(i-H)*BR+k],b,i,hist.data(),learning);\nrecv31(i,b);rec29_step(i);','receive56(i,b,learning);rec29_step(i);')
Path('engine/deep_v56_index.cpp').write_text(s)
