"""Fresh-process replay of trained weights and free word generation."""
import json
import numpy as np
from model import Brain,ROOT
from train import record,metric,tokens

def load():
    cfg=json.loads((ROOT/'training.json').read_text())['config']
    with np.load(ROOT/'trained.npz',allow_pickle=False) as d:
        brain=Brain(d['vocab'].tolist(),**cfg)
        brain.restore(d['conductance'])
        return brain,d['readout'],d['bias']

def main():
    b,w,bias=load()
    corpus=json.loads((ROOT/'corpus.json').read_text())
    xt,yt=record(b,corpus[2])
    with np.load(ROOT/'test_features.npz',allow_pickle=False) as ref:
        assert np.array_equal(xt,ref['features']) and np.array_equal(yt,ref['labels'])
    stories=[]
    for first,expected,_ in corpus[2]:
        out,stop=b.generate(w,bias,tokens(first),limit=12)
        phrase=' '.join(out).replace(' .','.')
        stories.append(dict(prompt=first,expected=expected,output=phrase,stopped=stop,exact=phrase==expected and stop))
    examples={}
    for prompt in ([],['днём','белка'],['утром','мальчик'],['наука']):
        out,stop=b.generate(w,bias,prompt)
        examples[' '.join(prompt) or '<bos>']=dict(suffix=' '.join(out).replace(' .','.'),stopped=stop,
            unknown_words=[s for s in prompt if s not in b.ids])
    # Reset recurrent conductances to the original initialization, keep trained decoder.
    cfg=json.loads((ROOT/'training.json').read_text())['config']
    fresh=Brain(b.vocab,**cfg)
    xa,ya=record(fresh,corpus[2])
    result=dict(identical_features_after_reload=True,teacher_forced=metric(xt,yt,w,bias),
        reset_recurrent_weights=metric(xa,ya,w,bias),exact_stories=sum(r['exact'] for r in stories),
        stopped_stories=sum(r['stopped'] for r in stories),stories=stories,examples=examples)
    (ROOT/'evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
