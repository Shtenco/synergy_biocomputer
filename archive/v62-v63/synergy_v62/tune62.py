"""Persist an experimentally selected decay constant without re-teaching."""
import argparse,ctypes as ct,json,shutil
from pathlib import Path
import run62 as r
import migrate62 as m
import unify61 as u

def main(a):
 e,d,p,active,inh,paths,period,w2,hold,outgoal,nov,comp=r.load(a.cp);l=e.l;l.mark_auto36.argtypes=[ct.c_int,ct.c_float];l.mark_auto36.restype=ct.c_int;assert l.mark_auto36(inh[0],a.tau)==0
 old=json.loads((a.cp/'manifest.json').read_text());hashes=u.save_native(e,a.out);shutil.copy2(a.cp/'steps.json',a.out/'steps.json');hashes['steps.json']=u.tr.sha(a.out/'steps.json');assert all(hashes[x]==old['files'][x] for x in ('base.bin','chem.bin','bank.bin','steps.json'))
 x=(a.cp/'graph.bin').read_bytes();y=(a.out/'graph.bin').read_bytes();assert x[:68]==y[:68] and x[72:]==y[72:] and x[68:72]!=y[68:72]
 old.update(files=hashes,auto_gaba_tau_ms=a.tau,parent_manifest_sha256=u.tr.sha(a.cp/'manifest.json'));u.tr.dump(a.out/'manifest.json',old);print('TAU ONLY',a.tau,hashes,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--tau',type=float,default=6);main(p.parse_args())
