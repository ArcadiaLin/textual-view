"""CAL-fit/SELECT-check component cost diagnostics; no end-to-end claims."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
from scipy.optimize import nnls

import lab


def fit_check(chunks):
    train=[r for r in chunks if r['roles']==['cal']]
    test=[r for r in chunks if r['roles']==['select']]
    if len(train)<3 or not test:return {'status':'insufficient complete CAL/SELECT chunks','chunks':chunks}
    x=np.array([r['features'] for r in train],dtype=float)
    scale=np.maximum(x.max(axis=0),1)
    coef,_=nnls(x/scale,np.array([r['seconds'] for r in train]))
    coef/=scale
    observed=np.array([r['seconds'] for r in test])
    predicted=np.array([np.dot(r['features'],coef) for r in test])
    return {'coefficients':coef.tolist(),'CAL_chunks':len(train),'SELECT_chunks':len(test),'MAE_seconds':float(np.abs(predicted-observed).mean()),'MAPE':float(np.mean(np.abs(predicted-observed)/observed)),'predicted':predicted.tolist(),'observed':observed.tolist(),'chunks':chunks,'uncertainty':'point diagnostic; no prediction-interval coverage claim'}


def main():
    if not lab.ISOLATED:return lab.sandbox([],script='cost22.py')
    root=Path('/work')
    bge=list(lab.jsonl(root/'bge22.scores.jsonl'))
    blocks=defaultdict(list)
    for r in bge:blocks[r['batch']].append(r)
    bge_chunks=[]
    for k,rr in sorted(blocks.items()):
        eligible=[r for r in rr if not r['over_limit']]
        if not eligible:continue
        maximum=max(r['input_tokens'] for r in eligible)
        n=len(eligible)
        bge_chunks.append({'batch':k,'roles':sorted({r['role'] for r in rr}),'features':[n,n*maximum,n*maximum**2],'seconds':rr[0]['batch_model_wall_seconds']})
    model_only=sum(r['seconds'] for r in bge_chunks)
    bge_run=json.loads((root/'bge22.run.json').read_text())
    baseline=list(lab.jsonl(root/'baseline.attempts.jsonl'))
    assert all(r.get('verdict') is not None for r in baseline),'baseline timing has retries or unresolved; need identity chunk grouping'
    blocks=defaultdict(list)
    for r in baseline:blocks[(r['attempt']-1)//64].append(r)
    base_chunks=[]
    for k,rr in sorted(blocks.items()):
        n=len(rr)
        base_chunks.append({'batch':k,'roles':sorted({r['role'] for r in rr}),'features':[n,sum(r['response']['usage']['prompt_tokens'] for r in rr)],'seconds':max(r['started_at']+r['wall_seconds'] for r in rr)-min(r['started_at'] for r in rr)})
    result={'scope':'component diagnostics, not measured end-to-end candidate time','BGE':{'features':['examples','padded_input_tokens','padded_squared_length_sum'],'calibration':fit_check(bge_chunks),'all_input_rows':len(bge),'over_limit':sum(r['over_limit'] for r in bge),'max_input_tokens':max(r['input_tokens'] for r in bge),'forward_pad_transfer_seconds':model_only,'hash_load_seconds':bge_run['load_and_hash_wall_seconds'],'active_scoring_program_seconds':bge_run['total_active_wall_seconds'],'other_program_seconds':bge_run['total_active_wall_seconds']-bge_run['load_and_hash_wall_seconds']-model_only,'container_initialization_and_imports':'must additionally use container start/finish ledger; not zero'},'9B':{'features':['examples','input_tokens'],'decode_tokens_per_record':8,'calibration':fit_check(base_chunks)},'limitations':['BGE scoring latency excludes tokenizer and hash/load time; these are separately charged.','9B input counts here are from paid calls, requiring a separately costed tokenizer for pre-execution use.','No extrapolation outside measured context lengths and batch/concurrency settings.','Fixed output grammar and singleton versus BGE batching are execution conditions, not interchangeable token prices.']}
    lab.dump(root/'operator22-cost-model.json',result)
    print(json.dumps({'component_models_complete':True,'BGE_MAPE':result['BGE']['calibration'].get('MAPE'),'9B_MAPE':result['9B']['calibration'].get('MAPE'),'BGE_rows':len(bge),'BGE_over_limit':result['BGE']['over_limit']}))


if __name__=='__main__':main()
