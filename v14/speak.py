"""Generate from the trained 500k-cell circuit or write and recall a cued fact."""
import argparse,contextlib,fcntl,hashlib,json,os,tempfile
from pathlib import Path
import numpy as np
from model import ROOT
from train import tokens
from memory import Episode,SUBJECTS,load_ready

def revise(mem,key,target):
    original=mem.state()
    others={k:mem.read(k)[0] for k in range(3) if k!=key}
    for attempt in range(1,4):
        mem.write(key,target)
        if mem.read(key)[0]==target and all(mem.read(k)[0]==v for k,v in others.items()):
            return attempt,True
    mem.restore(original)
    return 3,False

def main():
    parser=argparse.ArgumentParser()
    p=parser.add_subparsers(dest='cmd',required=True)
    chat=p.add_parser('generate');chat.add_argument('prompt',nargs='?',default='')
    for cmd in ('write','read','revise'):
        q=p.add_parser(cmd);q.add_argument('state',type=Path)
        q.add_argument('key',type=int,choices=range(3))
        if cmd!='read':q.add_argument('value',choices=SUBJECTS)
    args=parser.parse_args()
    b,w,bias=load_ready()
    if args.cmd=='generate':
        prompt=tokens(args.prompt);out,stop=b.generate(w,bias,prompt)
        print(json.dumps(dict(text=' '.join([*prompt,*out]).replace(' .','.'),stopped=stop,unknown=[s for s in prompt if s not in b.ids]),ensure_ascii=False))
        return
    mem=Episode(b)
    digest=hashlib.sha256((ROOT/'trained.npz').read_bytes()).hexdigest()
    lock=contextlib.nullcontext() if args.cmd=='read' else args.state.with_suffix(args.state.suffix+'.lock').open('a+b')
    with lock as fh:
        if fh is not None:fcntl.flock(fh,fcntl.LOCK_EX)
        if args.state.exists():
            with np.load(args.state,allow_pickle=False) as z:
                if str(z['brain'])!=digest:raise ValueError('Checkpoint identity mismatch')
                mem.restore(z['state'])
        elif args.cmd!='write':raise FileNotFoundError(args.state)
        if args.cmd=='read':
            v,signal=mem.read(args.key)
            words=[];stop=False
            if v is not None:
                prompt=['днём',SUBJECTS[v]];out,stop=b.generate(w,bias,prompt);words=prompt+out
            print(json.dumps(dict(text=' '.join(words).replace(' .','.'),stopped=stop,population_spikes=signal),ensure_ascii=False));return
        if args.cmd=='revise':
            attempts,accepted=revise(mem,args.key,SUBJECTS.index(args.value))
            if not accepted:raise SystemExit('Could not verify the revision; original file retained.')
        else:mem.write(args.key,SUBJECTS.index(args.value));attempts=1
        with tempfile.NamedTemporaryFile(dir=args.state.parent,suffix='.npz',delete=False) as f:name=f.name
        try:
            np.savez_compressed(name,brain=digest,state=mem.state());os.replace(name,args.state)
        finally:Path(name).unlink(missing_ok=True)
        print(json.dumps(dict(attempts=attempts,saved=True)))
if __name__=='__main__':main()
