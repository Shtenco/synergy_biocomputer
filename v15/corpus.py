"""Deterministic, small mixed-language pilot from recovered artifacts and synthetic stories."""
import json,random,re,zipfile,unicodedata,hashlib,argparse
from pathlib import Path

def normalize(s):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC',s).lower()).strip()

def synthetic(split):
    # Hold out names, objects and relational chains; grammar is still templated.
    sets={
        'train':(['лена','олег','вера','миша','ира','петя','саша','анна'],['ключ','камень','книга','мяч','лист','кубик'],['сад','дом','двор','парк','школа','гараж']),
        'dev':(['нина','павел','юля'],['зонт','шарф','карандаш'],['музей','лес','театр']),
        'test':(['алиса','роман','тимур'],['фонарь','конверт','компас'],['маяк','рынок','вокзал'])}
    names,objects,places=sets[split]
    rng=random.Random({'train':771,'dev':772,'test':773}[split]); rows=[]
    for i in range({'train':100,'dev':20,'test':20}[split]):
        a,b=rng.sample(names,2); obj=rng.choice(objects); p,q=rng.sample(places,2)
        s=rng.choice([f'{a} нашёл предмет: {obj}. место находки: {p}. затем {b} перенёс предмет в другое место: {q}. где теперь предмет? ответ: {q}.',f'у персонажа {a} был предмет: {obj}. персонаж {a} передал его персонажу {b}. кто теперь хранит предмет? ответ: {b}.',f'{a} записал наблюдение: предмет {obj} находится в месте {p}. позже появилась новая запись: предмет теперь в месте {q}. какая запись актуальна? ответ: {q}.'])
        rows.append(s)
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('recovery_zip',type=Path);ap.add_argument('seed_jsonl',type=Path);ap.add_argument('--output',type=Path,default=Path('corpus.json'));args=ap.parse_args()
    z=zipfile.ZipFile(args.recovery_zip); seed=[json.loads(l) for l in args.seed_jsonl.read_text().splitlines()]; out={}; seen=set()
    for split in ['train','dev','test']:
        raw=z.read(f'repo/v12/recovery/data/{split}.conllu').decode('utf-8');ud=[l[9:] for l in raw.splitlines() if l.startswith('# text = ')];random.Random(900+len(split)).shuffle(ud)
        sources={'ud':ud,'seed':[r['text'] for r in seed if r['split']==split],'synthetic':synthetic(split)}
        cap=4000 if split=='train' else 1000; out[split]=[]
        for source,rows in sources.items():
            n=0
            for raw in rows:
                s=normalize(raw)
                if not s or s in seen or len(s)>800: continue
                if n+len(s)+1>cap:continue
                out[split].append({'source':source,'text':s});seen.add(s);n+=len(s)+1
    args.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n'); print(json.dumps({k:{'documents':len(v),'characters':sum(len(x['text'])+1 for x in v),'sources':{s:sum(len(x['text'])+1 for x in v if x['source']==s) for s in ['ud','seed','synthetic']}} for k,v in out.items()},ensure_ascii=False))
if __name__=='__main__':main()
