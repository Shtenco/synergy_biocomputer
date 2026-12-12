"""Create an opt-in mode 2 of the historical V38 consolidation rule.
No other native code is changed. Do not overwrite the original source.
"""
import argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
assert a.source.resolve()!=a.destination.resolve()
s=a.source.read_text();i=s.index('extern "C" int f27_consolidate(');j=s.index('\n',i);v=s[i:j]
assert 'mode>1' in v and 'else v=x>0?xy/x:0;' in v and 'if(mode==1&&v<.75f)' in v
v=v.replace('mode>1','mode>2').replace('else v=x>0?xy/x:0;','else if(mode==1)v=x>0?xy/x:0;else v=std::min(xy,1.f);').replace('if(mode==1&&v<.75f)','if((mode==1||mode==2)&&v<.75f)')
a.destination.write_text(s[:i]+v+s[j:])
