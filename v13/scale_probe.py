"""Measure the original V4 reduced ensemble at the requested scale."""
from pathlib import Path
import argparse, hashlib, json, resource, sys, time
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument('models',type=Path)
    p.add_argument('--output',type=Path,default=Path('scale.json'))
    args=p.parse_args()
    sys.path.insert(0,str(args.models.resolve()/'APEX_BIO_V4'))
    from assembly import Network,encode
    with np.load(args.models/'APEX_BIO_V4/word_1000_42_full.npz',allow_pickle=False) as f:
        vocab=f['vocab'].tolist()
    start=time.perf_counter()
    net=Network(5000,len(vocab),42)
    before_w=net.w.copy()
    before_u=net.u.copy()
    phrase=['<bos>','днём','белка','нашла','ягоду','.','потом','она','спряталась','.','<eos>']
    ids=np.array([vocab.index(w) for w in phrase])
    built=time.perf_counter()
    feats=encode(ids,net.code,net.pre,net.w,net.u,net.usage,net.decay,True,True,False)
    phase=time.perf_counter()-built
    sp=feats[:,:net.n]>0
    result=dict(seed=42,modules=5000,principal_cells=net.n,inhibitory_proxies=5000*20,
                tokens=phrase,winners_per_step=sp.sum(axis=1).tolist(),distinct_winners=int(sp.any(axis=0).sum()),
                sensory_slots=net.w.size,recurrent_slots=net.u.size,
                changed_sensory=int((before_w!=net.w).sum()),changed_recurrent=int((before_u!=net.u).sum()),
                finite=bool(np.isfinite(feats).all() and np.isfinite(net.u).all() and np.isfinite(net.w).all()),
                init_seconds=built-start,encode_seconds_including_JIT=phase,
                peak_process_mib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                output_sha256=hashlib.sha256(feats.tobytes()).hexdigest())
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':
    main()
