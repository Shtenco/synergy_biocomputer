// Switch profiles only at an experimental episode boundary. Disabling or
// reconfiguring clears the new receptor states; it is not a physical reset model.
extern "C" int receptor29(int on,float te,float tn,float ts,float ti,float tb,float tr,float tu,float nmda,float gabab,float scale){
 const float p[]={te,tn,ts,ti,tb,tr,tu,nmda,gabab,scale};for(float x:p)if(!std::isfinite(x))return -1;
 if(N<=0||on<0||on>1||te<=0||tn<=0||ts<=0||ti<=0||tb<=0||tr<=0||tu<=0||nmda<0||gabab<0||scale<=0)return -1;
 rec29_on=on!=0;rec29.assign(rec29_on?N:0,{});const float tau[]={te,tn,ts,ti,tb};for(int k=0;k<5;k++)rec29_decay[k]=expf(-DT/tau[k]);
 rec29_tr=tr;rec29_tu=tu;rec29_nmda=nmda;rec29_gabab=gabab;rec29_scale=scale;return 0;
}
// Import immutable graph contact/weight export for scale-migration probes.
// Validate entire graph first; no partial mutation on invalid input.
extern "C" int graph29_import(int n,const int* p,const float* w){
 if(fgroups<2||n<0||n>5000000||!p||!w)return -1;
 std::vector<std::vector<F27Edge>> fresh(N);
 for(int k=0;k<n;k++){
  int dst=p[5*k],src=p[5*k+1],l=p[5*k+2],d=p[5*k+3],ex=p[5*k+4];
  if(dst<foffset||src<foffset||dst>=foffset+fgroups*S27||src>=foffset+fgroups*S27||(dst%5==0&&ex!=1)||l<0||l>4096||d<1||d>=Q||ex<0||ex>1||(src%5!=0)!=bool(ex)||!std::isfinite(w[k])||w[k]<0||w[k]>3)return -2;
  F27Edge z{};make_syn(z.s,src,dst,l,false);z.s.comp=0;z.s.exc=ex;z.s.w=w[k];z.s.d=d;z.s.last=t;z.link=l;fresh[dst].push_back(z);
 }
 int maxlink=-1;for(int k=0;k<n;k++)maxlink=std::max(maxlink,p[5*k+2]);fedges.swap(fresh);fen.assign(maxlink+1,1);flinks.clear();return 0;
}
// Fixed local E->I relay inside a retrieved semantic assembly. It carries
// activity (not a host-selected label) to that assembly's veto interneurons.
extern "C" int relay29(int group,int link,float weight){
 if(group<0||group>=fgroups||link<0||link>=(int)fen.size()||!std::isfinite(weight)||weight<=0||weight>3)return -1;
 for(int j=0;j<I27;j++)for(int k=0;k<W27;k++)f27_add(link,fi(group,j),fe(group,k),true,weight,1);
 return 0;
}
