"""All unused combinations of the archived four Russian story schemas."""
import itertools,json
from memory import load_ready
from model import ROOT
from train import tokens
def main():
    b,w,bias=load_ready()
    corpus=sum(json.loads((ROOT/'corpus.json').read_text()),[])
    old={first for first,_,_ in corpus};rows=[]
    for group in range(4):
        examples=[(first[:-1].split(),end) for first,end,g in corpus if g==group]
        pools=[sorted({words[k] for words,_ in examples}) for k in range(4)]
        expected=examples[0][1]
        for words in itertools.product(*pools):
            first=' '.join(words)+'.'
            if first in old:continue
            out,stop=b.generate(w,bias,tokens(first),limit=12)
            result=' '.join(out).replace(' .','.')
            rows.append(dict(prompt=first,expected=expected,output=result,stopped=stop,correct=stop and result==expected))
    assert len(rows)==128
    (ROOT/'novel.json').write_text(json.dumps(dict(n=len(rows),exact=sum(r['correct'] for r in rows),rows=rows),ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
