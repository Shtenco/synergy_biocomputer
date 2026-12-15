from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'deep_v24.cpp').read_text(); marker='\nextern "C" int init('
assert s.count(marker)==1
s=s.replace(marker,'\n'+(p/'concept25.inc').read_text()+marker)
assert s.count('chain_clear();multi_clear();N=cells;')==1
s=s.replace('chain_clear();multi_clear();N=cells;','chain_clear();multi_clear();concept_clear();N=cells;')
assert s.count('chain_receive(i,b);multi_receive(i,b);')==1
s=s.replace('chain_receive(i,b);multi_receive(i,b);','chain_receive(i,b);multi_receive(i,b);concept_receive(i,b);')
(p/'deep.cpp').write_text(s+'\n'+(p/'extra25.inc').read_text())
