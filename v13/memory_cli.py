"""Write or recall one association with the physical solver and the word generator."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import numpy as np
from pilot import Speech, SUBJECTS, speak

def main():
    p=argparse.ArgumentParser()
    p.add_argument('models',type=Path);p.add_argument('physical',type=Path)
    p.add_argument('memory',type=Path,help='NPZ file of fast conductances')
    p.add_argument('--seed',type=int,default=305)
    commands=p.add_subparsers(dest='action',required=True)
    for name in ('read','write','revise'):
        cmd=commands.add_parser(name)
        cmd.add_argument('key',type=int,choices=range(3))
        if name!='read':cmd.add_argument('subject',choices=SUBJECTS)
    a=p.parse_args()
    sys.path.insert(0,str(a.physical.resolve()/'APEX_BIO_V9'))
    from checkpoint import build,load,step,save
    net,mask=build(a.seed)
    if a.action in ('write','revise'):
        with a.memory.with_suffix(a.memory.suffix+'.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            state=load(a.memory,net,mask) if a.memory.exists() else np.zeros(len(mask))
            if a.action=='revise':
                if not a.memory.exists():raise FileNotFoundError(a.memory)
                from verified_write import revise
                state,attempts,accepted=revise(net,mask,state,a.key,SUBJECTS.index(a.subject))
                if not accepted:raise SystemExit(f'Revision unconfirmed after {attempts} writes. Prior state retained.')
            else:
                state,r=step(net,mask,state,a.key,SUBJECTS.index(a.subject))
                if not r['finite'] or r['invalid']:raise RuntimeError(r)
            with NamedTemporaryFile(dir=a.memory.parent,suffix='.npz',delete=False) as f:temp=Path(f.name)
            try:
                save(temp,net,mask,state)
                os.replace(temp,a.memory)
            finally:
                temp.unlink(missing_ok=True)
        print('OK')
    else:
        state=load(a.memory,net,mask)
        _,r=step(net,mask,state,a.key)
        if not r['finite'] or r['invalid']:raise RuntimeError(r)
        speech=Speech(a.models.resolve())
        result=Path(__file__).with_name('pilot_results.json')
        speech.weights=np.array(json.loads(result.read_text())['language']['weights_HH_V4_V7'])
        print(json.dumps(dict(spikes=r['spikes'],**speak(speech,r['pred'])),ensure_ascii=False))
if __name__=='__main__':main()
