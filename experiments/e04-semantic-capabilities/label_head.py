"""Ordinary LLM as a one-token binary classifier, with explicit readout protocol.

The two-label conditional probability is not assumed to be calibrated. The
assistant prefix skips reasoning; this is a distinct physical alternative.
"""
import argparse
import asyncio
import json
from pathlib import Path

from api import credentials, execute, freeze, sha

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('root',type=Path)
    a=p.parse_args();credentials(ROOT);out=a.root/'llm-label-head'
    if a.action=='prepare':
        tokenizer=Path('/srv/models/Qwen3.8-27B/tokenizer.json')
        vocab=json.loads(tokenizer.read_text())['model']['vocab']
        true_id,false_id=vocab['TRUE'],vocab['FALSE']
        plan=[]
        for task in json.loads((a.root/'tasks.json').read_text()):
            system,user=[m['content'] for m in task['llm_messages']]
            prompt=f'<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<answer>'
            plan.append({'kind':'llm','endpoint':'http://127.0.0.1:30001/v1/completions',
                         'metadata':{'task_id':task['task_id'],'query_id':task['query_id'],'mode':'llm-label-head'},
                         'payload':{'model':'qwen3.8-27b','prompt':prompt,'temperature':0.,'max_tokens':1,'logprobs':2,
                                    'logit_bias':{str(true_id):100.,str(false_id):100.}}})
        freeze(out,plan,{'tokenizer_sha256':sha(tokenizer),'true_token_id':true_id,'false_token_id':false_id,
                         'readout':'conditional softmax over TRUE and FALSE token logprobs after explicit answer prefix; both biased equally; not sequence probability or calibrated semantic probability',
                         'tasks_sha256':sha(a.root/'tasks.json')})
    else:asyncio.run(execute(out,8,timeout=180))


if __name__=='__main__':main()
