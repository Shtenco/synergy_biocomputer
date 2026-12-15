"""Reconstruct from immutable V28 solver, add isolated receptor dynamics and V30 trace."""
from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'deep_v28_parent.cpp').read_text()
def replace(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
replace('std::vector<float> x,y,xy;int n=0,delay=1;};','std::vector<float> x,y,xy,trace30;bool pending30=false;int n=0,delay=1;};')
replace('void f27_clear(){','\n'+(p/'receptor29.inc').read_text()+'\nvoid f27_clear(){rec29_clear();')
replace('if(fen[z.link]&&z.s.w>0)lex_fast_event(z.s,b,i);','if(fen[z.link]&&z.s.w>0){if(rec29_on)rec29_event(z.s,b,i);else lex_fast_event(z.s,b,i);}')
replace('chain_receive(i,b);multi_receive(i,b);','rec29_step(i);chain_receive(i,b);multi_receive(i,b);')
replace('float nmda=a.s[1]/','float nmda=(a.s[1]+rec29_g(i,c,1))/')
replace('float e=a.s[0]+a.s[2]+','float e=(a.s[0]+rec29_g(i,c,0))+(a.s[2]+rec29_g(i,c,2))+')
replace('float inh=a.s[3];potassium+=a.s[4]+z.girk;','float inh=a.s[3]+rec29_g(i,c,3);potassium+=a.s[4]+rec29_g(i,c,4)+z.girk;')
replace('extern "C" void reset_probe(){','extern "C" void reset_probe(){rec29_reset();')
(p/'apex_bio_v27'/'deep.cpp').write_text(s+'\n'+(p/'delayed30.inc').read_text()+'\n'+(p/'receptor29_api.inc').read_text())
