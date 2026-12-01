"""Trusted preparation and isolated operator development. Never prints row labels."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import httpx
import numpy as np
import pandas as pd

import e2_prompts as prompts

EXP = Path(__file__).resolve().parent
ISOLATED = os.environ.get("E08_ISOLATED") == "1"
REPO = Path('/hidden-repository') if ISOLATED else EXP.parents[1]
RUN = REPO / "runs/operator-zoo-independent/v1"
E2 = REPO / "experiments/e02-semceb-oracle"
CFG = json.loads((EXP / "protocol.json").read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def jsonl(path):
    with Path(path).open() as f:
        for line in f:
            yield json.loads(line)


def split(group):
    b = int(hashlib.sha256(f"{CFG['seed']}:{group}".encode()).hexdigest(), 16) % 100
    return "fit" if b < 30 else "cal" if b < 45 else "select" if b < 60 else "validation"


def prepare():
    """Trusted custodian. No record contents or label counts in stdout."""
    if ISOLATED:
        raise RuntimeError("custodian cannot run in strategy process")
    data_manifest = json.loads((E2 / "data/manifest.json").read_text())
    dataset_manifest = json.loads((E2 / "outputs/dataset/dataset_manifest.json").read_text())
    assert dataset_manifest["complete"]
    paths = [(E2 / data_manifest['queries_file']['path'], data_manifest['queries_file']['sha256'])]
    paths += [(E2 / x['path'], x['sha256']) for x in data_manifest['slices'].values()]
    paths += [(E2 / x['path'], x['sha256']) for x in dataset_manifest['artifacts'].values()]
    verified = []
    for p, expected in paths:
        actual = sha(p)
        if actual != expected:
            raise RuntimeError(f"input hash mismatch: {p.name}")
        verified.append({'path': str(p.relative_to(REPO)), 'sha256': actual})
    rows = [json.loads(x) for x in (E2 / 'data/queries_89.jsonl').read_text().splitlines()]
    tables = {name: pd.read_parquet(E2 / spec['path']) for name, spec in data_manifest['slices'].items()}
    grouped = {}
    entities = []
    for name, table in tables.items():
        grouped[name] = {}
        for row in table.to_dict('records'):
            parent = row.get('parent_asin')
            group = str(parent) if pd.notna(parent) and str(parent) else str(row.get('asin') or row['doc_id'])
            role = split(group)
            grouped[name].setdefault(role, []).append((group, row))
            entities.append({'table': name, 'id': row['doc_id'], 'group': group, 'role': role})
    # E2 output schema stays private to this custodian.
    labels = {op: pd.read_parquet(E2 / f'outputs/dataset/{op}_labels.parquet') for op in ['filter','join']}
    # Only operator 22 is materialized now. Other operators keep the same global entity map.
    qids = CFG['operator22']['development_queries'] + CFG['operator22']['validation_queries']
    manifest = []
    for q in rows:
        qid = int(q['id'])
        if qid not in qids:
            continue
        qlabels = labels[q['op']]
        qlabels = qlabels[qlabels['query_id'] == qid]
        ycol = 'verdict' if 'verdict' in qlabels else 'label'
        # Label column is explicit and verified below, no missing row defaults.
        lookup = {}
        for r in qlabels.to_dict('records'):
            lookup[(str(r['left_doc_id']), str(r.get('right_doc_id') or ''))] = int(r[ycol])
        roles = ['fit','cal','select','validation'] if qid in CFG['development_queries'] else ['validation']
        for role in roles:
            private = RUN / ('evaluator' if role == 'validation' else 'development')
            base = private / 'inputs'
            xfile = base / f'Q{qid:03d}-{role}.jsonl'
            yfile = base / f'Q{qid:03d}-{role}.labels.jsonl'
            xfile.parent.mkdir(parents=True, exist_ok=True)
            count = 0
            left = grouped[q['left_table']].get(role, [])
            right = grouped[q['right_table']].get(role, []) if q['op']=='join' else [(None,None)]
            with xfile.open('w') as xf, yfile.open('w') as yf:
                for lg, lrow in left:
                    for rg, rrow in right:
                        lid, rid = str(lrow['doc_id']), '' if rrow is None else str(rrow['doc_id'])
                        key = (lid, rid)
                        if key not in lookup or lookup[key] not in [0,1]:
                            raise RuntimeError('missing or nonbinary frozen label')
                        prompt = prompts.build_filter_prompt(q,lrow) if rrow is None else prompts.build_join_prompt(q,lrow,rrow)
                        identity = f'Q{qid:03d}:{lid}:{rid}'
                        xf.write(json.dumps({'id': identity, 'qid': qid, 'role': role, 'groups': [lg] if rg is None else [lg,rg], 'op': q['op'], 'system': prompts.SYSTEM_PROMPT_FILTER if rrow is None else prompts.SYSTEM_PROMPT_JOIN, 'prompt': prompt}, ensure_ascii=False)+'\n')
                        yf.write(json.dumps({'id': identity,'label': lookup[key]})+'\n')
                        count += 1
            manifest.append({'qid': qid,'role': role,'rows': count,'input': str(xfile.relative_to(RUN)),'input_sha256': sha(xfile),'labels_sha256': sha(yfile), 'unique_groups': len({g for g,_ in left} | {g for g,_ in right if g is not None})})
    dump(RUN/'preflight/input-verification.json', verified)
    dump(RUN/'preflight/entities.json', entities)
    dump(RUN/'preflight/splits.json', manifest)
    dump(RUN/'preflight/protocol.json', CFG)
    dump(RUN/'preflight/code-hashes.json', {str(p.name): sha(p) for p in EXP.iterdir() if p.suffix in ['.py','.json','.toml','.lock']})
    print(json.dumps({'prepared': True, 'tasks': manifest}, ensure_ascii=False))


def sandbox(command, script='lab.py'):
    assert not ISOLATED
    output = RUN/'development/outputs'
    output.mkdir(parents=True,exist_ok=True)
    runtime = Path(sys.base_prefix).resolve()
    runtime_alias = Path(os.readlink(EXP/'.venv/bin/python')).parent.parent
    args = ['bwrap','--unshare-all','--share-net','--die-with-parent','--new-session','--ro-bind','/usr','/usr','--ro-bind','/lib','/lib','--ro-bind','/lib64','/lib64','--proc','/proc','--dev','/dev','--tmpfs','/tmp','--ro-bind',str(runtime),str(runtime),'--ro-bind',str(EXP),'/app','--ro-bind',str(RUN/'development/inputs'),'/inputs','--bind',str(output),'/work','--setenv','E08_ISOLATED','1','--setenv','HOME','/tmp','--setenv','PYTHONDONTWRITEBYTECODE','1','--setenv','OPENBLAS_NUM_THREADS','1','--chdir','/app','/app/.venv/bin/python','/app/lab.py'] + command
    args[1:1] = ['--ro-bind',str(runtime),str(runtime_alias)]
    args[-len(command)-1 if command else -1] = '/app/'+script
    return subprocess.run(args,check=True)


def isolation_check():
    if not ISOLATED:
        return sandbox(['isolation-check'])
    forbidden = [str(E2/'outputs'), '/home/lzx/projs/textual-view/experiments/e02-semceb-oracle/outputs/dataset/filter_labels.parquet','/home/lzx/projs/textual-view/runs','/inputs/Q034-validation.labels.jsonl','/proc/1/root/home/lzx/projs/textual-view']
    checks = {}
    for p in forbidden:
        try:
            with Path(p).open('rb') as f:
                f.read(1)
            checks[p] = False
        except (OSError, PermissionError):
            checks[p] = True
    with Path('/inputs/Q028-fit.jsonl').open('rb') as f:
        allowed = bool(f.read(1))
    result = {'forbidden_paths_inaccessible': checks,'development_input_readable': allowed,'passed': all(checks.values()) and allowed}
    dump('/work/isolation.json',result)
    print(json.dumps(result))
    if not result['passed']:
        raise RuntimeError('isolation gate failed')


async def baseline_inner(roles, thinking=False, suffix='baseline', qids=None, max_calls=12000):
    assert ISOLATED, 'runtime model calls must run in the whitelist sandbox'
    if not json.loads(Path('/work/isolation.json').read_text())['passed']:
        raise RuntimeError('isolation gate missing')
    model = CFG['primary_model']
    ledger = Path('/work')/f'{suffix}.attempts.jsonl'
    predictions = Path('/work')/f'{suffix}.predictions.jsonl'
    completed = {r['id'] for r in jsonl(predictions)} if predictions.exists() else set()
    prior = list(jsonl(ledger)) if ledger.exists() else []
    calls = len(prior)
    if calls >= max_calls:
        raise RuntimeError('request budget already exhausted')
    items = []
    for qid in qids or CFG['operator22']['development_queries']:
        for role in roles:
            items.extend(x for x in jsonl(f'/inputs/Q{qid:03d}-{role}.jsonl') if x['id'] not in completed)
    started = time.time()
    source_sha = sha(__file__)
    protocol_sha = sha(EXP/'protocol.json')
    cpu = time.process_time()
    sem = asyncio.Semaphore(model['concurrency'])
    # Appending is synchronous within the event loop: every attempt is flushed before continuation.
    with ledger.open('a') as log, predictions.open('a') as pred:
        async with httpx.AsyncClient(timeout=180,trust_env=False) as client:
            async def run(item):
                nonlocal calls
                async with sem:
                    payload = {'model':model['name'],'messages':[{'role':'system','content':item['system']},{'role':'user','content':item['prompt']}], 'temperature':0,'top_p':1,'seed':CFG['seed'],'max_tokens':1024 if thinking else 64,'chat_template_kwargs':{'enable_thinking':thinking}}
                    if not thinking:
                        payload.update(CFG['development_format_refinement']['baseline_format'])
                    body_hash = hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
                    transport_failures = format_failures = 0
                    verdict = None
                    while True:
                        if calls >= max_calls:
                            break
                        calls += 1
                        t = time.time()
                        rec = {'id': item['id'],'qid': item['qid'],'role':item['role'],'request':payload,'request_sha256':body_hash,'started_at':t,'attempt':calls}
                        try:
                            response = await client.post(model['endpoint']+'/chat/completions',json=payload)
                            rec['status_code'] = response.status_code
                            try:
                                data = response.json()
                            except ValueError:
                                data = {'body':response.text}
                            rec['response'] = data
                            if response.status_code != 200:
                                rec['error'] = 'http_error'
                                transport_failures += 1
                            else:
                                choice = data['choices'][0]
                                verdict = prompts.parse_verdict(choice['message'].get('content'))
                                if verdict is None or choice.get('finish_reason')=='length':
                                    verdict = None
                                    format_failures += 1
                                    rec['error'] = 'invalid_or_truncated_answer'
                        except Exception as e:
                            rec['error'] = f'{type(e).__name__}: {e}'
                            transport_failures += 1
                        rec['wall_seconds'] = time.time()-t
                        rec['verdict'] = verdict
                        log.write(json.dumps(rec,ensure_ascii=False)+'\n'); log.flush()
                        if verdict is not None or transport_failures>1 or format_failures>1:
                            break
                    result = {'id':item['id'],'qid':item['qid'],'role':item['role'],'verdict':verdict,'request_sha256':body_hash,'groups':item['groups']}
                    pred.write(json.dumps(result)+'\n'); pred.flush()
            # Bounded task creation; a transport outage must not spawn an unbounded backlog.
            for i in range(0,len(items),64):
                if calls>=max_calls or time.time()-started>=6*3600:
                    break
                await asyncio.gather(*(run(item) for item in items[i:i+64]))
                print(json.dumps({'stage':suffix,'completed_new':min(i+64,len(items)),'calls':calls,'elapsed_seconds':round(time.time()-started,1)}),flush=True)
    dump(Path('/work')/f'{suffix}.run.json',{'stage':suffix,'new_input_rows':len(items),'calls_total':calls,'started_at':started,'finished_at':time.time(),'active_wall_seconds':time.time()-started,'client_cpu_seconds':time.process_time()-cpu,'thinking':thinking,'protocol_sha256':protocol_sha,'code_sha256':source_sha,'resume_skipped':len(completed)})


def develop22():
    if not ISOLATED:
        return sandbox(['develop22'])
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss
    from scipy.stats import beta
    import joblib
    t = time.time(); cpu = time.process_time()
    rows = {role:[] for role in ['fit','cal','select']}
    for role in rows:
        for qid in CFG['operator22']['development_queries']:
            ys = {x['id']:x['label'] for x in jsonl(f'/inputs/Q{qid:03d}-{role}.labels.jsonl')}
            for x in jsonl(f'/inputs/Q{qid:03d}-{role}.jsonl'):
                rows[role].append(dict(x,label=ys[x['id']]))
    predictions = {x['id']: x['verdict'] for x in jsonl('/work/baseline.predictions.jsonl')}
    if any(x['id'] not in predictions or predictions[x['id']] is None for rr in rows.values() for x in rr):
        raise RuntimeError('complete baseline gate failed')
    metrics = []
    for C in CFG['operator22']['lexical_C']:
        estimator = Pipeline([('tfidf', FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),max_features=20000)),('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=20000))])),('classifier',LogisticRegression(C=C,solver='liblinear',random_state=CFG['seed'],max_iter=1000))])
        estimator.fit([x['prompt'] for x in rows['fit']],[x['label'] for x in rows['fit']])
        cells = {}
        for role in ['cal','select']:
            lexical = estimator.predict([x['prompt'] for x in rows[role]])
            cells[role] = {}
            for qid in CFG['operator22']['development_queries']+['pooled']:
                selected = [(x,int(l)) for x,l in zip(rows[role],lexical) if qid=='pooled' or x['qid']==qid]
                block = []
                for a in [0,1]:
                    for b in [0,1]:
                        cell = [x for x,l in selected if l==a and predictions[x['id']]==b]
                        pos = sum(x['label'] for x in cell)
                        n = len(cell)
                        error = sum(x['label']!=b for x in cell)
                        groups = len({g for x in cell for g in x['groups']})
                        block.append({'lexical':a,'qwen':b,'n':n,'positive':pos,'qwen_errors':error,'groups':groups,'p_positive_beta_mean':(pos+1)/(n+2),'p_positive_descriptive_beta_95':[float(beta.ppf(.025,pos+1,n-pos+1)),float(beta.ppf(.975,pos+1,n-pos+1))], 'beta_interval_is_cluster_valid':False,'eligible_for_routing':groups>=30})
                cells[role][str(qid)] = block
        # A disagreement detector is assessed on SELECT, never selected on V feedback.
        errors = np.array([predictions[x['id']]!=x['label'] for x in rows['select']])
        lex = estimator.predict([x['prompt'] for x in rows['select']])
        disagree = np.array([int(l)!=predictions[x['id']] for x,l in zip(rows['select'],lex)])
        entry = {'C':C,'cells':cells,'select_disagreement_fraction':float(disagree.mean()),'select_error_capture':float((disagree & errors).sum()/errors.sum()) if errors.sum() else None,'select_baseline_errors':int(errors.sum()),'select_lexical_errors':int(sum(l!=x['label'] for l,x in zip(lex,rows['select'])))}
        metrics.append(entry)
        joblib.dump(estimator,f'/work/lexical-C{C}.joblib')
        # Artifact contains only D predictions; runtime features never contain IDs, groups or labels.
        with Path(f'/work/lexical-C{C}.select.jsonl').open('w') as f:
            for x,l in zip(rows['select'],lex):
                f.write(json.dumps({'id':x['id'],'lexical':int(l),'qwen':predictions[x['id']]})+'\n')
    result = {'stage':'operator22_development','quality_tolerance':.005,'configs':metrics,'cpu_seconds':time.process_time()-cpu,'wall_seconds':time.time()-t,'limitation':'Beta intervals are descriptive; entity dependence requires cluster intervals before admission. No V access. Full-9B proxy route adds CPU/review work; no computational savings asserted.'}
    dump('/work/operator22-development.json',result)
    print(json.dumps({'stage':'develop22','configs':len(metrics),'fit_rows':len(rows['fit']),'cal_rows':len(rows['cal']),'select_rows':len(rows['select']),'cpu_seconds':result['cpu_seconds']}))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare','isolation-check','baseline','develop22','synthetic-check'])
    args=parser.parse_args()
    if args.command=='prepare': prepare()
    elif args.command=='isolation-check': isolation_check()
    elif args.command=='baseline':
        if ISOLATED: asyncio.run(baseline_inner(['fit','cal','select']))
        else: sandbox(['baseline'])
    elif args.command=='develop22': develop22()
    elif args.command=='synthetic-check':
        payload={'model':CFG['primary_model']['name'],'messages':[{'role':'system','content':prompts.SYSTEM_PROMPT_FILTER},{'role':'user','content':'Condition: text mentions blue. Record: blue paper. Output <answer>TRUE</answer> or <answer>FALSE</answer>.'}],'temperature':0,'top_p':1,'seed':CFG['seed'],'max_tokens':64,'chat_template_kwargs':{'enable_thinking':False}}
        t=time.time()
        response=httpx.post(CFG['primary_model']['endpoint']+'/chat/completions',json=payload,timeout=180,trust_env=False)
        result={'request':payload,'status':response.status_code,'response':response.json(),'wall_seconds':time.time()-t}
        dump(RUN/'preflight/synthetic-check.json',result)
        print(json.dumps({'status':response.status_code,'verdict':prompts.parse_verdict(result['response'].get('choices',[{'message':{}}])[0]['message'].get('content'))}))


if __name__=='__main__': main()
