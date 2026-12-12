"""Continue lexical training on the migrated joint V76 candidate, not V74.
Reuse original V69 teacher protocol. Preserve all specialized graph contacts.
"""
import argparse
from pathlib import Path
import train69, expand76, migrate62 as m
m.ENG=m.R/'engine/deep_v76.so';m.SRC=m.R/'engine/deep_v76.cpp';train69.v65=expand76
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--cp',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--stop',type=int,required=True);a.add_argument('--interval',type=int,default=16);train69.train(a.parse_args())
