// V23.1 extension: isolated teacher event permits local associative overwrite.
// No class IDs supplied to the update. Only synapse pre/post activity.
extern "C" int chain_revise(int link,float rate,float target_weight){
 if(link<0||link>1||chain_ids.empty()||rate<0||rate>1||target_weight<0||target_weight>3)return -1;
 int K=CL*WIDTH;
 for(int j=0;j<K;j++)for(int k=0;k<K;k++){
  auto &s=chain_syn[(link*K+j)*K+k];
  float pre=std::min(1.f,cell[s.pre].spikes),post=std::min(1.f,cell[chain_ids[(link+1)*K+j]].spikes);
  s.w=cl(s.w+rate*pre*(target_weight*post-s.w),0.f,3.f);
 }
 return 0;
}
// Native extension snapshot; parent save_state/load_state is separate.
// Both files are required for a V23 continuation.
namespace {struct ChainHeader{uint64_t magic;uint32_t cells,topology,time,mask,rows0,rows1,syn_bytes;};}
extern "C" int chain_save(const char* path){
 if(chain_ids.empty())return -1;FILE* f=fopen(path,"wb");if(!f)return -1;
 ChainHeader h{};h.magic=0x42494f323343484eULL;h.cells=N;h.topology=seed;h.time=t;h.mask=chain_mask;h.rows0=chain_rows[0];h.rows1=chain_rows[1];h.syn_bytes=sizeof(Syn);
 bool ok=fwrite(&h,sizeof(h),1,f)==1&&write_vec(f,chain_syn)&&write_vec(f,chain_joint)&&write_vec(f,chain_marg);if(fclose(f))ok=false;return ok?0:-2;
}
extern "C" int chain_load(const char* path){
 if(chain_ids.empty())return -1;FILE* f=fopen(path,"rb");if(!f)return -1;ChainHeader h{};
 bool ok=fread(&h,sizeof(h),1,f)==1&&h.magic==0x42494f323343484eULL&&h.cells==(uint32_t)N&&h.topology==(uint32_t)seed&&h.time==t&&h.mask<=3&&h.syn_bytes==sizeof(Syn);
 // Read into temporary copies to avoid partial mutation on malformed input.
 auto s=chain_syn;auto j=chain_joint;auto m=chain_marg;
 ok=ok&&read_vec(f,s)&&read_vec(f,j)&&read_vec(f,m)&&fgetc(f)==EOF;fclose(f);
 if(!ok)return -2;chain_syn.swap(s);chain_joint.swap(j);chain_marg.swap(m);chain_mask=h.mask;chain_rows[0]=h.rows0;chain_rows[1]=h.rows1;return 0;
}
