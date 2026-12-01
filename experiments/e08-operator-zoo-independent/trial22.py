"""Isolated label-free CPU/BGE routing and real singleton 9B execution."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import time

import httpx
import joblib

import lab
from policy22 import plan


async def execute(args,rows,decisions):
    semaphore=asyncio.Semaphore(8)
    calls=0
    cap=args.call_cap
    with Path('/work/attempts.jsonl').open('x') as f, Path('/work/dispatches.jsonl').open('x') as dispatch:
        async with httpx.AsyncClient(timeout=180,trust_env=False) as client:
            async def item(row,decision):
                nonlocal calls
                if not decision['route_9B']:return
                async with semaphore:
                    payload={'model':'qwen3.5-9b','messages':[{'role':'system','content':row['system']},{'role':'user','content':row['prompt']}],'temperature':0,'top_p':1,'seed':20261130,'max_tokens':64,'chat_template_kwargs':{'enable_thinking':False},'structured_outputs':{'regex':'<answer>(TRUE|FALSE)</answer>'}}
                    transport=format_failures=0
                    verdict=None
                    while calls<cap:
                        calls+=1
                        t=time.time()
                        rec={'id':row['id'],'qid':row['qid'],'attempt':calls,'started_at':t,'request':payload,'request_sha256':hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()}
                        dispatch.write(json.dumps(rec)+'\n');dispatch.flush()
                        verdict=None
                        try:
                            response=await client.post(args.endpoint+'/chat/completions',json=payload)
                            rec['status_code']=response.status_code
                            rec['response']=response.json()
                            if response.status_code!=200:
                                rec['error']='http_error';transport+=1
                            else:
                                choice=rec['response']['choices'][0]
                                verdict=lab.prompts.parse_verdict(choice['message'].get('content'))
                                if choice['finish_reason']=='length' or verdict is None:
                                    verdict=None;format_failures+=1;rec['error']='invalid_or_truncated_answer'
                        except Exception as e:
                            rec['error']=f'{type(e).__name__}: {e}';transport+=1
                        rec.update(wall_seconds=time.time()-t,verdict=verdict)
                        f.write(json.dumps(rec)+'\n');f.flush()
                        if verdict is not None or transport>1 or format_failures>1:break
                    decision['prediction']=verdict
            for i in range(0,len(rows),64):
                await asyncio.gather(*(item(r,d) for r,d in zip(rows[i:i+64],decisions[i:i+64])))
    return calls


def main():
    assert lab.ISOLATED
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['proxies','execute'])
    parser.add_argument('--fraction',type=float)
    parser.add_argument('--baseline',action='store_true')
    parser.add_argument('--endpoint',default='http://127.0.0.1:30013/v1')
    parser.add_argument('--call-cap',type=int,default=0)
    args=parser.parse_args()
    started=time.time();cpu=time.process_time()
    assert not list(Path('/inputs').glob('*.labels.jsonl'))
    forbidden='/home/lzx/projs/textual-view/experiments/e02-semceb-oracle/outputs/dataset/filter_labels.parquet'
    try:
        with open(forbidden,'rb') as f:f.read(1)
        raise RuntimeError('host labels exposed')
    except FileNotFoundError:pass
    rows=[]
    for p in sorted(Path('/inputs').glob('Q*.jsonl')):rows.extend(lab.jsonl(p))
    if any(any(key in r for key in ['label','y','gold','qwen','verdict']) for r in rows):raise RuntimeError('forbidden runtime fields')
    policy=json.loads(Path('/policy/policy22.json').read_text())
    if args.phase=='proxies':
        estimator=joblib.load(f"/policy/lexical-C{policy['C']}.joblib")
        predicted=estimator.predict([r['prompt'] for r in rows])
        with Path('/work/lexical.jsonl').open('x') as f:
            for r,p in zip(rows,predicted):f.write(json.dumps({'id':r['id'],'lexical':int(p)})+'\n')
        lab.dump('/work/proxies.json',{'rows':len(rows),'wall_seconds':time.time()-started,'CPU_core_seconds':time.process_time()-cpu})
        return
    if args.baseline:
        decisions=[{'id':r['id'],'qid':r['qid'],'route_9B':True,'prediction':None} for r in rows]
    else:
        lexical={r['id']:r['lexical'] for r in lab.jsonl('/work/lexical.jsonl')}
        scores={r['id']:r for r in lab.jsonl('/work/bge22.scores.jsonl')}
        decisions=plan(rows,[lexical[r['id']] for r in rows],scores,policy['profile'],policy['threshold'],args.fraction)
    calls=asyncio.run(execute(args,rows,decisions))
    with Path('/work/predictions.jsonl').open('x') as f:
        for r in decisions:f.write(json.dumps(r)+'\n')
    lab.dump('/work/execute.json',{'rows':len(rows),'calls':calls,'unresolved':sum(r['prediction'] is None for r in decisions),'routed_9B':sum(r['route_9B'] for r in decisions),'baseline':args.baseline,'fraction':args.fraction,'wall_seconds':time.time()-started,'CPU_core_seconds':time.process_time()-cpu,'policy_sha256':lab.sha('/policy/policy22.json'),'code_sha256':lab.sha(__file__)})


if __name__=='__main__':main()
