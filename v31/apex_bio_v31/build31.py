"""Build the V29-R solver with the independent V31 capacity extension."""
from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'deep_v29_parent.cpp').read_text()
marker='\nextern "C" int init(int cells,int topology,int threads)'
assert s.count(marker)==1
s=s.replace(marker,'\n'+(p/'capacity31.inc').read_text()+marker)
a='chain_clear();multi_clear();concept_clear();lex_clear();f27_clear();u27_clear();N=cells;'
assert s.count(a)==1;s=s.replace(a,'clear31();'+a)
a='rec29_step(i);chain_receive(i,b);';assert s.count(a)==1;s=s.replace(a,'recv31(i,b);'+a)
a='extern "C" void reset_probe(){rec29_reset();';assert s.count(a)==1;s=s.replace(a,a+'reset31();')
(p/'apex_bio_v27'/'deep.cpp').write_text(s)
