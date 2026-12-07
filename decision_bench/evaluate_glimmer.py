"""Score caller-supplied choices using one forward pass per ordering."""
import argparse
import json
import time
from pathlib import Path
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from cases import items, ordered, prompt


def evaluate(checkpoint, template_path, adapter, destination):
    tokenizer=AutoTokenizer.from_pretrained(checkpoint)
    template=Path(template_path).read_text()
    model=AutoModelForImageTextToText.from_pretrained(checkpoint,dtype=torch.bfloat16,device_map={'':'cuda'},attn_implementation='sdpa').eval()
    if adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,adapter).eval()
    letters='ABC'
    token_ids=[]
    for letter in letters:
        encoded=tokenizer.encode(letter,add_special_tokens=False)
        if len(encoded)!=1: raise ValueError(f'{letter} requires {len(encoded)} tokens')
        token_ids.append(encoded[0])
    def probabilities(row, keys):
        rendered=tokenizer.apply_chat_template([{'role':'user','content':prompt(row,keys)}],chat_template=template,add_generation_prompt=True,tokenize=False)+' to=user<|message|>'
        encoded=tokenizer(rendered,add_special_tokens=False,return_tensors='pt').to('cuda')
        for letter, tid in zip(letters,token_ids):
            assert tokenizer.encode(rendered+letter,add_special_tokens=False)[-1]==tid
        with torch.inference_mode():
            logits=model(**encoded,use_cache=False,logits_to_keep=1).logits[0,-1,token_ids].float()
            return logits.softmax(dim=-1).cpu().tolist()
    sample=next(items('train'))
    probabilities(sample,ordered(sample,0))
    with open(destination,'w',buffering=1) as f:
        for row in [*items('test'), *items('transfer')]:
            for rotation in range(1 if row['domain']=='WANLI' else 3):
                keys=ordered(row,rotation)
                t=time.monotonic()
                probs=dict(zip(keys,probabilities(row,keys)))
                result={'id':row['id'],'group':row['group'],'rotation':rotation,'order':keys,'probs':probs,
                        'choice':max(probs,key=probs.get),'model':'trained-glimmer' if adapter else 'base-glimmer',
                        'seconds':round(time.monotonic()-t,5)}
                f.write(json.dumps(result)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint')
    p.add_argument('template')
    p.add_argument('destination')
    p.add_argument('--adapter')
    a=p.parse_args()
    evaluate(a.checkpoint,a.template,a.adapter,a.destination)
