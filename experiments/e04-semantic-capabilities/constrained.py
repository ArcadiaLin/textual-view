"""Versioned output-format alternative after the unconstrained short mode failed.

Original 24-token results are preserved. Only the output language changes;
the E2 semantic prompt and permitted fields remain identical.
"""
import argparse
import asyncio
import json
from pathlib import Path

from api import credentials, execute, freeze, sha

ROOT = Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','run'])
    p.add_argument('root',type=Path)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    credentials(ROOT)
    name='llm-format-smoke' if a.smoke else 'llm-constrained'
    out=a.root/name
    if a.action=='prepare':
        tasks=json.loads((a.root/'tasks.json').read_text())
        if a.smoke: tasks=[next(t for t in tasks if t['query_id']==0)]
        plan=[{'kind':'llm','endpoint':'http://127.0.0.1:30001/v1/chat/completions',
               'metadata':{'task_id':t['task_id'],'query_id':t['query_id'],'mode':name},
               'payload':{'model':'qwen3.8-27b','messages':t['llm_messages'],'temperature':0.,'max_tokens':24,
                          'chat_template_kwargs':{'enable_thinking':False},'regex':'<answer>(TRUE|FALSE)</answer>',
                          'logprobs':True,'top_logprobs':5}} for t in tasks]
        freeze(out,plan,{'tasks_sha256':sha(a.root/'tasks.json'),'reason':'Unconstrained short mode produced no parseable labels; new output grammar, unchanged semantic prompt.'})
    else:
        asyncio.run(execute(out,1 if a.smoke else 8,timeout=180))


if __name__=='__main__':main()
