// Episode-window eligibility bridge: capture measured presynaptic spikes,
// associate later postsynaptic spikes. No host-supplied class or intermediate ID.
// Experimental window-level trace, not a calibrated molecular eligibility model.
extern "C" int f30_capture_pre(int l){
 if(l<0||l>=(int)flinks.size())return -1;
 auto &p=flinks[l];p.trace30.resize(p.src.size());
 for(size_t k=0;k<p.src.size();k++)p.trace30[k]=f27_act(p.src[k]);
 p.pending30=true;return 0;
}
extern "C" int f30_observe_post(int l,float retention){
 if(l<0||l>=(int)flinks.size()||!std::isfinite(retention)||retention<=0||retention>1)return -1;
 auto &p=flinks[l];if(!p.pending30)return -2;
 for(size_t k=0;k<p.src.size();k++)p.x[k]+=retention*p.trace30[k];
 for(size_t j=0;j<p.dst.size();j++){
  float y=f27_act(p.dst[j]);p.y[j]+=y;
  for(size_t k=0;k<p.src.size();k++)p.xy[j*p.src.size()+k]+=retention*p.trace30[k]*y;
 }
 p.n++;p.pending30=false;std::fill(p.trace30.begin(),p.trace30.end(),0.f);return 0;
}
