from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'deep_v23.cpp').read_text()
marker='\nextern "C" int init('
assert s.count(marker)==1
s=s.replace(marker,'\n'+(p/'circuit24.inc').read_text()+marker)
s=s.replace('chain_clear();N=cells;', 'chain_clear();multi_clear();N=cells;')
s=s.replace('chain_receive(i,b);','chain_receive(i,b);multi_receive(i,b);')
(p/'deep.cpp').write_text(s+(p/'extension_v23.cpp').read_text()+(p/'snapshot24.inc').read_text())
