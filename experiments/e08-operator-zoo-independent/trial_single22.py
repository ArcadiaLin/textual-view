"""Executable matched control in the same label-free sandbox as trial22.py."""
import argparse
import asyncio
import json
from pathlib import Path
import time

import joblib

import lab
from policy22 import plan
from trial22 import execute


def main():
    assert lab.ISOLATED
    parser=argparse.ArgumentParser();parser.add_argument('--endpoint',default='http://127.0.0.1:30013/v1');parser.add_argument('--call-cap',type=int,required=True);args=parser.parse_args()
    t=time.time();cpu=time.process_time()
    if list(Path('/inputs').glob('*.labels.jsonl')):raise RuntimeError('labels exposed')
    rows=[]
    for p in sorted(Path('/inputs').glob('Q*.jsonl')):rows.extend(lab.jsonl(p))
    policy=json.loads(Path('/policy/policy22-single.json').read_text())
    estimator=joblib.load(f"/policy/lexical-C{policy['C']}.joblib")
    lexical=estimator.predict([r['prompt'] for r in rows])
    constant={r['id']:{'score':0.0} for r in rows}
    decisions=plan(rows,lexical,constant,policy['profile'],policy['threshold'],policy['fraction'])
    calls=asyncio.run(execute(args,rows,decisions))
    with Path('/work/predictions.jsonl').open('x') as f:
        for d in decisions:f.write(json.dumps(d)+'\n')
    lab.dump('/work/execute.json',{'kind':'single lexical control','rows':len(rows),'calls':calls,'unresolved':sum(d['prediction'] is None for d in decisions),'BGE_calls':0,'wall_seconds':time.time()-t,'CPU_core_seconds':time.process_time()-cpu,'policy_sha256':lab.sha('/policy/policy22-single.json'),'source_sha256':lab.sha(__file__)})


if __name__=='__main__':main()
