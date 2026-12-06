// Native base+bank stream checkpoint. Other cognitive graphs remain frozen and disabled.
// Only load trusted, SHA256-verified snapshots from the same solver ABI.
namespace {struct BankHeader31 {uint64_t magic,count,parent,updates;uint32_t cells,topology,time,syn_bytes,enabled;};}
extern "C" int bank31_save(const char* path){
 if(bank31.empty())return -1;FILE* f=fopen(path,"wb");if(!f)return -2;
 BankHeader31 h{};h.magic=0x42494f3331424e4bULL;h.count=bank31.size();h.parent=parent_slots31;h.updates=updates31;h.cells=N;h.topology=seed;h.time=t;h.syn_bytes=sizeof(Syn);h.enabled=enabled31;
 bool ok=fwrite(&h,sizeof(h),1,f)==1&&write_vec(f,bank31);if(fclose(f))ok=false;return ok?0:-3;
}
extern "C" int bank31_load(const char* path){
 if(bank31.empty())return -1;FILE* f=fopen(path,"rb");if(!f)return -2;BankHeader31 h{};
 bool ok=fread(&h,sizeof(h),1,f)==1&&h.magic==0x42494f3331424e4bULL&&h.count==bank31.size()&&h.parent==parent_slots31&&h.cells==(uint32_t)N&&h.topology==(uint32_t)seed&&h.time==t&&h.syn_bytes==sizeof(Syn)&&h.enabled<=1;
 if(!ok){fclose(f);return -3;}
 // First pass validates every contact against deterministic topology without
 // allocating an additional full 24.5-million-contact copy in RAM.
 Syn q{};for(size_t k=0;k<bank31.size();k++){auto &s=bank31[k];if(fread(&q,sizeof(q),1,f)!=1||q.pre!=s.pre||q.d!=s.d||q.comp!=s.comp||q.exc!=s.exc||q.last>t||!std::isfinite(q.w)||q.w<0||q.w>.1f||!std::isfinite(q.r)||q.r<0||q.r>1||!std::isfinite(q.u)||q.u<0||q.u>1||!std::isfinite(q.elig)){fclose(f);return -4;}}
 if(fgetc(f)!=EOF||fseek(f,sizeof(h),SEEK_SET)){fclose(f);return -5;}
 ok=read_vec(f,bank31);fclose(f);if(!ok)return -6;updates31=h.updates;enabled31=h.enabled!=0;return 0;
}
