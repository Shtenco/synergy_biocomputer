"""Replay identical prompts with frozen decoders. No feedback from test cases."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
from pilot import Speech
p=argparse.ArgumentParser()
p.add_argument('models',type=Path);p.add_argument('v12',type=Path)
p.add_argument('--output',type=Path,default=Path('compare_stories.json'))
a=p.parse_args();s=Speech(a.models.resolve())
from language import tokens
rows=json.loads((a.models/'APEX_BIO_V3/corpus.json').read_text())[2]
report={}
for name,w in [('v4',[0,1,0]),('v7',[0,0,1]),('mixture',[0,.5,.5]),('v12-sample-seed42',None)]:
    if w:
        s.weights=np.array(w);s.continuation.cache_clear()
    details=[]
    for first,expected,_ in rows:
        if w:
            out,stop=s.continuation(tuple(tokens(first,'word')))
            text=' '.join(out).replace(' .','.')
        else:
            prefix=first+' '
            generated=subprocess.check_output(['node',str(a.v12/'generate.cjs'),str(a.v12/'restored/v12-width-50.v8.gz'),prefix,'42'],text=True).rstrip('\n')
            assert generated.startswith(prefix)
            text=generated[len(prefix):];stop=len(text)<120
        details.append(dict(prompt=first,expected=expected,output=text,exact=text==expected and stop))
    report[name]=dict(exact=sum(r['exact'] for r in details),total=len(details),details=details)
a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
