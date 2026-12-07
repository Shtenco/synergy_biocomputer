// V48: episode-window local overwrite of a deterministic association.
// The input to this API is a captured pre-spike trace and the current post-spikes,
// not state labels, expected answers or the old successor. Other contacts untouched.
extern "C" int f48_overwrite(int l,float gain){
 if(l<0||l>=int(flinks.size())||!std::isfinite(gain)||gain<=0||gain>3)return -1;
 auto &p=flinks[l];if(!p.pending30)return -2;
 int src=-1,dst=-1,npre=0,npost=0;
 for(size_t k=0;k<p.src.size();k++)if(p.trace30[k]>=.75f){src=p.src[k];npre++;}
 for(int d:p.dst)if(f27_act(d)>=.75f){dst=d;npost++;}
 p.pending30=false;std::fill(p.trace30.begin(),p.trace30.end(),0.f);
 if(npre!=1||npost!=1)return 0;
 for(auto &row:fedges)row.erase(std::remove_if(row.begin(),row.end(),[l,src](const F27Edge &z){return z.link==l&&z.s.pre>=foffset+src*S27&&z.s.pre<foffset+(src+1)*S27;}),row.end());
 for(int j=0;j<W27;j++)for(int k=0;k<W27;k++)f27_add(l,fe(dst,j),fe(src,k),true,gain/W27,p.delay);
 return 1;
}
