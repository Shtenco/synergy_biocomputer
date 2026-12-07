"""Cache published spike IDs by ring slot, with unchanged event and arithmetic order."""
from pathlib import Path
s=Path('engine/deep_v56_index.cpp').read_text()
def sub(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
sub('bool index56_ready=false;', 'bool index56_ready=false;\nstd::array<std::vector<uint32_t>,Q> active57;')
sub('pending56.clear();pending56.resize(N);touched56.clear();index56_ready=true;', '''pending56.clear();pending56.resize(N);touched56.clear();
 for(int slot=0;slot<Q;slot++){auto &v=active57[slot];v.clear();for(int p=0;p<N;p++)if(hist[size_t(slot)*N+p])v.push_back(p);}
 index56_ready=true;''')
sub('  const uint8_t* ring=hist.data()+size_t((t+Q-d)%Q)*N;\n  size_t base=size_t(d)*N;\n  for(int p=0;p<N;p++)if(ring[p])for(size_t k=offset56[base+p];k<offset56[base+p+1];k++){', '  size_t base=size_t(d)*N;\n  for(uint32_t p:active57[(t+Q-d)%Q])for(size_t k=offset56[base+p];k<offset56[base+p+1];k++){')
sub('lex_monitor();\n// Snapshot', '''{auto &v=active57[t%Q];v.clear();const uint8_t* ring=hist.data()+size_t(t%Q)*N;for(int p=0;p<N;p++)if(ring[p])v.push_back(p);}
lex_monitor();
// Snapshot''')
sub('std::fill(hist.begin(),hist.end(),0);for(auto &z:zone)', 'std::fill(hist.begin(),hist.end(),0);for(auto &v:active57)v.clear();for(auto &z:zone)')
# The receptor relaxation coefficient is constant across cells, steps and runs.
sub('void modulate33(Cell& b,const Zone& z){float e[12]={};', '''void modulate33(Cell& b,const Zone& z){static const auto coef=[](){std::array<float,R36> a{};for(int r=0;r<R36;r++)a[r]=-expm1f(-1.f/receptors36[r].tau);return a;}();float e[12]={};''')
sub('(target-b.rx33[r])*(-expm1f(-1.f/p.tau))', '(target-b.rx33[r])*coef[r]')
Path('engine/deep_v57_index.cpp').write_text(s)
