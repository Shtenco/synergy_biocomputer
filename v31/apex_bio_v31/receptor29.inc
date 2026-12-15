// V29-R: separate somatic receptor state for F27 graph only.
// Parent Comp/Syn ABI and conductances are unchanged. Parameters are engineering
// hypotheses, not fitted human receptor kinetics. 5 states share soma voltage.
std::vector<std::array<float,5>> rec29;
bool rec29_on=false;
std::array<float,5> rec29_decay={.967216f,.998668f,.991701f,.987578f,.999334f};
float rec29_tr=30,rec29_tu=15,rec29_nmda=.05f,rec29_gabab=0,rec29_scale=1.3f;
void rec29_clear(){rec29.clear();rec29_on=false;}
void rec29_reset(){for(auto &a:rec29)a.fill(0);}
void rec29_event(Syn &s,Cell &b,int i){
 if(!hist[((t+Q-s.d)%Q)*N+s.pre])return;
 arrivals[i]++;float elapsed=float(t-s.last)*DT,U=s.exc?.25f:.42f;
 if(chem_on){s.r=1-(1-s.r)*expf(-elapsed/rec29_tr);s.u=s.u*expf(-elapsed/rec29_tu);s.u+=U*(1-s.u);}else{s.r=1;s.u=U;}
 float amp=cl(s.u*(chem_on?zone[b.zone].release:1.f),0,.98f)*s.r;s.r-=amp;s.last=t;relsum[i]+=amp;releases[i]+=amp>0;
 float w=s.w*amp*rec29_scale;auto &a=rec29[i];
 if(s.exc){a[0]+=w;a[1]+=rec29_nmda*w;a[2]+=.05f*w;}else{a[3]+=w;a[4]+=rec29_gabab*w;}
}
void rec29_step(int i){if(rec29_on)for(int k=0;k<5;k++)rec29[i][k]*=rec29_decay[k];}
float rec29_g(int i,int c,int k){return rec29_on&&c==0?rec29[i][k]:0.f;}
