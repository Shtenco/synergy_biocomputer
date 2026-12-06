// Constant-family hypothesis: repeated teacher activation establishes an output
// independent of the input. This is a supplied inductive prior, not a discovered law.
extern "C" int multi_constant_update(int l,float strength){
 if(l<0||l>=(int)mpaths.size()||strength<0||strength>3)return -1;
 auto &p=mpaths[l];for(int j=0;j<mk;j++){bool y=cell[mids[p.to*mk+j]].spikes>0;for(int k=0;k<mk;k++)msyn[p.first+j*mk+k].w=y?strength:0.f;}return 0;
}
// V25 extension checkpoint (matching native executable; trusted hash-verified files).
// Must be stored with the V21 base snapshot and active V23/V24 extensions.
namespace {struct ConceptHeader{uint64_t magic;uint32_t cells,topology,time,sources,targets,fan,enabled,rng,syn_bytes;uint64_t rewired,learned;};}
extern "C" int concept_save(const char* path){
 if(!csn)return -1;FILE* f=fopen(path,"wb");if(!f)return -1;ConceptHeader h{};h.magic=0x42494f3235434f4eULL;h.cells=N;h.topology=seed;h.time=t;h.sources=csn;h.targets=ctn;h.fan=cfan;h.enabled=cenabled;h.rng=crng;h.syn_bytes=sizeof(Syn);h.rewired=crewired;h.learned=clearned;
 bool ok=fwrite(&h,sizeof(h),1,f)==1&&write_vec(f,csrc)&&write_vec(f,cdst)&&write_vec(f,cuses)&&write_vec(f,csyn);if(fclose(f))ok=false;return ok?0:-2;
}
extern "C" int concept_load(const char* path){
 if(!csn)return -1;FILE* f=fopen(path,"rb");if(!f)return -1;ConceptHeader h{};
 bool ok=fread(&h,sizeof(h),1,f)==1&&h.magic==0x42494f3235434f4eULL&&h.cells==(uint32_t)N&&h.topology==(uint32_t)seed&&h.time==t&&h.sources==(uint32_t)csn&&h.targets==(uint32_t)ctn&&h.fan==(uint32_t)cfan&&h.enabled<=1&&h.rng&&h.syn_bytes==sizeof(Syn);
 auto src=csrc;auto dst=cdst;auto use=cuses;auto syn=csyn;ok=ok&&read_vec(f,src)&&read_vec(f,dst)&&read_vec(f,use)&&read_vec(f,syn)&&src==csrc&&dst==cdst&&fgetc(f)==EOF;fclose(f);if(!ok)return -2;
 uint64_t total=0;for(int j=0;j<ctn;j++){if(use[j]<0)return -3;total+=use[j];std::vector<int> seen;for(int k=0;k<cfan;k++){size_t z=(size_t)j*cfan+k;auto &s=syn[z];auto &o=csyn[z];if(!std::binary_search(src.begin(),src.end(),(int)s.pre)||std::find(seen.begin(),seen.end(),s.pre)!=seen.end()||s.d!=o.d||s.comp!=o.comp||s.exc!=o.exc||s.last>t||!std::isfinite(s.w)||s.w<0||s.w>3||!std::isfinite(s.r)||s.r<0||s.r>1||!std::isfinite(s.u)||s.u<0||s.u>1||!std::isfinite(s.elig))return -3;seen.push_back(s.pre);}}
 if(total!=h.learned)return -3;cuses.swap(use);csyn.swap(syn);cenabled=h.enabled;crng=h.rng;crewired=h.rewired;clearned=h.learned;return 0;
}
