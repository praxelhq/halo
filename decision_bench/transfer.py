"""Build a deterministic transfer test from the official WANLI test split.

Source: Liu et al., WANLI (EMNLP 2022), CC BY 4.0.
https://huggingface.co/datasets/alisawuffles/WANLI
We select and reformat 90 examples and retain their original labels and identifiers.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REVISION = '61c95318fd71c55b6ba355d76253254615f387ec'
URL = f'https://huggingface.co/datasets/alisawuffles/WANLI/resolve/{REVISION}/test.jsonl'
OUT = Path(__file__).with_name('wanli90.jsonl')
CRITERIA = {'entailment':'The claim follows from the passage.',
            'contradiction':'The claim is incompatible with the passage.',
            'neutral':'Neither the claim nor its negation follows from the passage.'}

def build():
    with urlopen(URL,timeout=30) as response:
        original=[json.loads(line) for line in response if line.strip()]
    def rank(row):
        return hashlib.sha256(('halo-transfer-v1/'+str(row['id'])).encode()).digest()
    counts=Counter()
    seen=set()
    result=[]
    for row in sorted(original,key=rank):
        gold=row['gold']
        if counts[gold]>=30 or row['premise'] in seen: continue
        seen.add(row['premise']); counts[gold]+=1
        item={'id':f"wanli-{row['id']}",'group':str(row['id']),'domain':'WANLI',
              'state':row['premise'],'question':f"How does the passage relate to this claim: {row['hypothesis']}",
              'criteria':CRITERIA,'gold':gold}
        result.append(item)
        if len(result)==90: break
    assert counts==Counter({k:30 for k in CRITERIA})
    OUT.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result))

if __name__=='__main__': build()
