"""V3 corpus and n-gram baseline, preserved for V4 experiments."""
import re,math
from collections import Counter,defaultdict
import numpy as np

def corpus(seed=42):
    groups=[(['кот','пёс'],['увидел','нашёл','заметил'],['мяч','лист','камень','след'],'потом он подошёл.'),(['девочка','мама'],['прочитала','открыла','взяла'],['книгу','тетрадь','газету','записку'],'потом она улыбнулась.'),(['птица','белка'],['нашла','заметила','увидела'],['ветку','шишку','ягоду','траву'],'потом она спряталась.'),(['мальчик','ученик'],['нарисовал','сделал','увидел'],['дом','круг','корабль','рисунок'],'потом он рассказал.')]
    rng=np.random.default_rng(seed);split=[[],[],[]]
    for label,(subjects,verbs,objects,continuation) in enumerate(groups):
        rows=[(f'{t} {s} {v} {o}.',continuation,label) for t in ('утром','днём','вечером') for s in subjects for v in verbs for o in objects]
        order=rng.permutation(len(rows))[:40]
        for part,ids in enumerate((order[:24],order[24:32],order[32:40])):split[part].extend(rows[i] for i in ids)
    for part in split:rng.shuffle(part)
    assert len(set(r[0] for part in split for r in part))==sum(map(len,split))
    return split


def tokens(text,mode):
    if mode=='char':return list(text)
    words=re.findall(r'[а-яё]+|[.!?]',text)
    if mode!='syllable':return words
    out=[]
    for word in words:
        start=0
        for i,c in enumerate(word):
            if c in 'аеёиоуыэюя' and any(v in 'аеёиоуыэюя' for v in word[i+1:]):
                out.append(word[start:i+1]);start=i+1
        out.append(word[start:]+'|')
    return out


def prepare(mode):
    parts=corpus();raw=[]
    for part in parts:
        rows=[]
        for a,b,label in part:
            s=['<bos>']+tokens(a if mode=='sentence' else a+' '+b,'word' if mode=='sentence' else mode)
            if mode=='sentence':rows.append((s,label))
            else:rows.append((s+['<eos>'],None))
        raw.append(rows)
    vocab=sorted({x for row,_ in raw[0] for x in row});vocab.append('<unk>');ids={x:i for i,x in enumerate(vocab)}
    data=[]
    for part in raw:
        out=[]
        for row,label in part:
            x=np.array([ids.get(x,ids['<unk>']) for x in row],np.int64)
            if label is None:out.append((x[:-1],x[1:]))
            else:
                y=np.full(len(x),-1,np.int64);y[-1]=label;out.append((x,y))
        data.append(out)
    return vocab,data


def baseline(train,test,no,order):
    counts=defaultdict(Counter)
    for x,y in train:
        hist=[]
        for a,b in zip(x,y):
            hist.append(int(a))
            if b<0:continue
            for k in range(min(order-1,len(hist))+1):counts[tuple(hist[-k:]) if k else ()][int(b)]+=1
    good=total=0;loss=0.
    for x,y in test:
        hist=[]
        for a,b in zip(x,y):
            hist.append(int(a))
            if b<0:continue
            p=np.full(no,1/no)
            for k in range(min(order-1,len(hist))+1):
                ct=counts.get(tuple(hist[-k:]) if k else ())
                if ct:
                    z=sum(ct.values());p*=3/(z+3)
                    for j,c in ct.items():p[j]+=c/(z+3)
            good+=np.argmax(p)==b;loss-=math.log(max(1e-12,p[b]));total+=1
    return dict(accuracy=good/total,perplexity=math.exp(loss/total),targets=total)


