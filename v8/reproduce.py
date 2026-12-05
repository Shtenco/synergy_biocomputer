"""Reproduce all completed conditions in the V8 report, sequentially."""
import sys,subprocess,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def invoke(*args):
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})

suite=sys.argv[1] if len(sys.argv)>1 else 'core'
if suite=='core':
    for s in (102,103,104):
        for m in ('full','fixed','erase'):invoke('binding.py','--seed',s,'--mode',m,'--count',36)
elif suite=='extra':
    specs=['102:short:90:36','102:duplicates:90:36','102:duplicate_fixed:90:36']
    specs += [f'{s}:full:300:18' for s in (102,103,104)] + ['102:fixed:300:18']
    specs += [f'{s}:noise:90:18' for s in (102,103,104)] + ['102:fine:90:18','103:duplicates:90:18','104:duplicates:90:18']
    invoke('robustness.py',*specs)
elif suite=='regional':
    for columns,count in ((1,9),(10,1)):
        for mode in ('full','fixed'):invoke('regional.py',f'102:{columns}:{mode}:{count}:16:0')
else:raise SystemExit('core | extra | regional')
