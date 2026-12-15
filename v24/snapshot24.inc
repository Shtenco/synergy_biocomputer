namespace {struct MultiHeader {uint64_t magic;uint32_t cells,topology,time,roles,classes,width,links,enabled,syn_bytes;};}
// Matching executable and topology, trusted hash-verified native snapshot only.
extern "C" int multi_save(const char* path){
 if(mpaths.empty())return -1;FILE* f=fopen(path,"wb");if(!f)return -1;MultiHeader h{};h.magic=0x42494f32344d554cULL;h.cells=N;h.topology=seed;h.time=t;h.roles=mr;h.classes=mc;h.width=mw;h.links=mpaths.size();h.enabled=menabled;h.syn_bytes=sizeof(Syn);
 bool ok=fwrite(&h,sizeof(h),1,f)==1&&write_vec(f,mids)&&write_vec(f,mkind);
 for(auto &p:mpaths){int a[4]={p.from,p.to,p.enabled?1:0,p.rows};ok=ok&&fwrite(a,sizeof(int),4,f)==4;}
 ok=ok&&write_vec(f,msyn)&&write_vec(f,mjoint)&&write_vec(f,mmarg);if(fclose(f))ok=false;return ok?0:-2;
}
extern "C" int multi_load(const char* path){
 if(mpaths.empty())return -1;FILE* f=fopen(path,"rb");if(!f)return -1;MultiHeader h{};
 bool ok=fread(&h,sizeof(h),1,f)==1&&h.magic==0x42494f32344d554cULL&&h.cells==(uint32_t)N&&h.topology==(uint32_t)seed&&h.time==t&&h.roles==(uint32_t)mr&&h.classes==(uint32_t)mc&&h.width==(uint32_t)mw&&h.links==mpaths.size()&&h.enabled<=1&&h.syn_bytes==sizeof(Syn);
 auto ids=mids;auto kind=mkind;auto paths=mpaths;auto syn=msyn;auto joint=mjoint;auto marg=mmarg;
 ok=ok&&read_vec(f,ids)&&read_vec(f,kind)&&ids==mids&&kind==mkind;
 for(auto &p:paths){int a[4]={};ok=ok&&fread(a,sizeof(int),4,f)==4&&a[0]==p.from&&a[1]==p.to&&(a[2]==0||a[2]==1)&&a[3]>=0;p.enabled=a[2]!=0;p.rows=a[3];}
 ok=ok&&read_vec(f,syn)&&read_vec(f,joint)&&read_vec(f,marg)&&fgetc(f)==EOF;fclose(f);if(!ok)return -2;
 // Reject altered fixed topology and out-of-range or nonfinite state.
 for(size_t j=0;j<syn.size();j++){auto &s=syn[j];auto &o=msyn[j];if(s.pre!=o.pre||s.d!=o.d||s.comp!=o.comp||s.exc!=o.exc||!std::isfinite(s.w)||s.w<0||s.w>3||!std::isfinite(s.r)||s.r<0||s.r>1||!std::isfinite(s.u)||s.u<0||s.u>1||!std::isfinite(s.elig)||s.last>t)return -3;}
 for(float x:joint)if(!std::isfinite(x)||x<0)return -3;for(float x:marg)if(!std::isfinite(x)||x<0)return -3;
 msyn.swap(syn);mjoint.swap(joint);mmarg.swap(marg);mpaths.swap(paths);menabled=h.enabled!=0;return 0;
}
