"""V67 long-horizon regression on an expanded checkpoint. Original V67 trace
and scoring functions unchanged. Optional historical mode disables only later
specialized links during inference; weights and checkpoints are untouched.
"""
import argparse,json
from pathlib import Path
import expand69 as ex
import cycle67
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cp',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=2);p.add_argument('--steps',type=int,default=2000);p.add_argument('--historical-only',action='store_true');a=p.parse_args();a.cut='none';a.out.mkdir(parents=True,exist_ok=False);x,m=ex.load(a.cp)
 if a.historical_only:
  old=json.loads(Path('veto67a/checkpoint/manifest.json').read_text());later=set(m['extra_cognitive_links'])-set(old['extra_cognitive_links']);x[3]=[k for k in x[3] if k not in later];print('Disabled later links:',len(later),flush=True)
 cycle67.trial(a,x,m)
