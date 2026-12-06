"""Post-hoc diagnostic Russian verbalizer. Reads only decoded IDs; no inference.
This is a text adapter, NOT a learned grammar or a neural speech generator.
"""
import argparse,json
from pathlib import Path
from causal_memory30 import NAMES,STATES
NAMES=NAMES+['замок']
GEN=['ящика','шкафа','контейнера','ларца','сейфа','сундука','люка','замка']
ACC=NAMES

def verbalize(row):
 o,p,a,s=(row.get(k) for k in ['decoded_object','decoded_property','decoded_action','decoded_state'])
 if o is None or p is None or a is None:return None
 action=['толкнуть '+ACC[o],'потянуть '+ACC[o],'повернуть ручку '+GEN[o]][a]
 if s is None:return f'Что произойдёт, если {action}? Надёжного прогноза пока нет.'
 return f'Если {action}, {NAMES[o]} будет {STATES[s]}. Тип механизма — {p+1}.'
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
 r=json.loads(a.source.read_text());out={'scope':__doc__,'source':a.source.name,'tests':{k:[{'recorded':x['text'],'corrected_adapter':verbalize(x),'strict_neural':x['strict']} for x in v['rows']] for k,v in r['tests'].items()}}
 a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
