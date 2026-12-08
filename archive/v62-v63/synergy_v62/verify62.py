"""Verify the supplied V62 evidence and native checkpoint hashes.
This checks recorded experiments, not a new physical simulation; see README
for independent replay commands. Parent files are included in the archive.
"""
from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads((R/p).read_text())
def rows(*paths):return sum([read(p)['rows'] for p in paths],[])
def main():
 cp=R/'training288/pair_000256';m=json.loads((cp/'manifest.json').read_text());assert all(sha(cp/k)==v for k,v in m['files'].items());assert sha(R/'engine/deep_v62.cpp')==m['source_sha256'] and sha(R/'engine/deep_v62.so')==m['engine_sha256'];steps=json.loads((cp/'steps.json').read_text());assert len(steps)==m['cursor']==256 and all(x['index']==i and x['pre_spiking']>0 and x['post_spiking']>0 for i,x in enumerate(steps));assert steps[219]['source']=='Несколько' and steps[219]['target']=='камней'
 a=read('evidence/migration.json');assert a['old_cells']==56700 and a['new_cells']==58700 and a['graph']['graph_contacts']==152640;assert a['base']['cell_records']==56700 and a['bank_synapses']==2721600
 rt=read('final_roundtrip/result.json');assert all(rt['roundtrip'].values()) and len(rt['remap'])==92 and rt['remaining_collisions']==0
 rr=rows('final_reg1/rows.json','final_reg2/rows.json');assert len(rr)==8 and all(x['two_exact'] and x['strict_silent'] and not x['late_selectors'] and not x['late_speech'] for x in rr)
 c=read('final_controls/controls.json');assert c['lexical_exact']==4 and all(x['expected']==x['got'] for x in c['predictions']) and c['exhausted']['action'] is None
 for name in ['continuous_tau6/result.json','continuous_reverse256/result.json']:
  x=read(name);assert x['first']['two_exact'] and x['first']['strict_silent'] and x['second']['two_exact'] and x['second']['strict_silent'] and not x['reset_between'] and not any(x['idle_speech_counts']) and x['gap_ms']==60
 fail=read('continuous600/result.json');assert fail['first']['two_exact'] and not fail['second']['two_exact']
 assert m['cognitive_weights_exact'] and m['cognitive_contacts']==127104 and m['physical']['invalid_compartment_steps']==0
 print('V62 archived evidence: 256 ordered pairs, 8/8 speech, 8/8 strict termination, 4/4 lexical, 2/2 predictions, 4/4 continuous episodes in two sequences, 4/4 native roundtrip. No replay claimed.')
if __name__=='__main__':main()
