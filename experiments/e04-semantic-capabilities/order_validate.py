"""Freeze three additional disjoint record cohorts; keep rubric and gate fixed."""
import argparse
import asyncio
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from api import credentials,execute,freeze,sha
from analyze import read_run,usage
from decision import binary_questions
from metrics import summary
from order_probe import LEVELS
from prepare import E2,field_text
from prompts import SYSTEM_PROMPT_JOIN,build_join_prompt

ROOT=Path(__file__).resolve().parents[2]


def prepare(root):
    out=root/'ordering-more';out.mkdir(parents=True,exist_ok=False)
    previous=json.loads((root/'ordering/tasks.json').read_text());excluded={t['left_doc_id']for t in previous}
    table=pd.read_parquet(E2/'data/slices/products_sf100.parquet')
    query=json.loads((root/'manifest.json').read_text())['queries']['64']
    label_path=E2/'outputs/raw/Q064.jsonl';snapshot=label_path.read_bytes()
    fingerprint=json.loads((E2/'outputs/raw/run_manifest.json').read_text())['run_fingerprint']
    labels={}
    for line in snapshot.splitlines():
        try:r=json.loads(line)
        except ValueError:continue
        if r.get('query_id')==64 and r.get('run_fingerprint')==fingerprint and r.get('verdict')in[0,1]:labels[r['left_doc_id'],r['right_doc_id']]=r['verdict']
    tasks=[];plan=[]
    model=os.environ.get('GEMINI_DECISION_MODEL','gemini-decision-1');endpoint=os.environ.get('GEMINI_DECISION_ENDPOINT','https://generativelanguage.googleapis.com/v1beta/decisions')
    for cohort,seed in enumerate([20261131,20261132,20261133],start=2):
        eligible=[i for i in range(len(table))if str(table.iloc[i].doc_id)not in excluded]
        indices=sorted(np.random.default_rng(seed).choice(eligible,8,replace=False).tolist())
        records=[table.iloc[i]for i in indices];excluded.update(str(r.doc_id)for r in records)
        for r in records:
            plan.append({'kind':'decision','endpoint':endpoint,'metadata':{'cohort':cohort,'doc_id':str(r.doc_id),'mode':'detail_score'},
                         'payload':{'model':model,'input':field_text(r,['description_json']),'questions':{'detail':{'type':'score','instructions':'Rate how detailed and specific the supplied product description itself is. Use the same fixed rubric for every record. Do not assess quality, usefulness or product relevance.','criteria':LEVELS}}}})
        for number,(l,r)in enumerate((l,r)for l in records for r in records):
            content=build_join_prompt(query,l,r).split('[Task]',1)[0].rstrip();key=f'cohort{cohort}_{number:03d}'
            task={'task_id':key,'cohort':cohort,'query_id':64,'left_doc_id':str(l.doc_id),'right_doc_id':str(r.doc_id),'content':content,
                  'rules':SYSTEM_PROMPT_JOIN.split('4. Keep your reasoning',1)[0].strip(),'label_qwen':labels.get((str(l.doc_id),str(r.doc_id)))}
            tasks.append(task)
            plan.append({'kind':'decision','endpoint':endpoint,'metadata':{'cohort':cohort,'task_id':key,'mode':'pair_noul'},
                         'payload':{'model':model,'input':content,'questions':{'noul_aligned':binary_questions(task)['noul_aligned']}}})
    learned=json.loads((root/'ordering/analysis.json').read_text())['cascades'][0]['threshold']
    (out/'tasks.json').write_text(json.dumps(tasks,ensure_ascii=False,indent=2))
    import hashlib
    freeze(out/'calls',plan,{'seeds':[20261131,20261132,20261133],'records_disjoint_from_all_prior_Q64_cohorts':True,
                            'frozen_threshold':learned,'frozen_threshold_source_sha256':sha(root/'ordering/analysis.json'),
                            'rubric':LEVELS,'reference_snapshot_bytes':len(snapshot),'reference_snapshot_sha256':hashlib.sha256(snapshot).hexdigest(),
                            'missing_labels':sum(t['label_qwen']is None for t in tasks),'tasks_sha256':sha(out/'tasks.json')})


def analyze(root):
    out=root/'ordering-more';tasks=json.loads((out/'tasks.json').read_text());_,good,_=read_run(out,'calls')
    scores={};pair={};costs={};build={};expected={}
    for r in good.values():
        m=r['metadata']
        if m['mode']=='detail_score':
            scores[m['doc_id']]=[float(r['parsed']['detail']['probabilities'][str(i)])for i in range(9)]
            expected[m['doc_id']]=r['parsed']['detail']['score'];build[m['doc_id']]=usage(r)['input']
        else:pair[m['task_id']]=r['parsed']['noul_aligned'];costs[m['task_id']]=usage(r)['input']
    threshold=json.loads((out/'calls/manifest.json').read_text())['metadata']['frozen_threshold']
    result=[]
    for cohort in [2,3,4]:
        ts=[t for t in tasks if t['cohort']==cohort];known=[t for t in ts if t['label_qwen']is not None]
        def proxy(t):
            if t['left_doc_id']==t['right_doc_id']:return 0.
            l,r=scores[t['left_doc_id']],scores[t['right_doc_id']]
            return sum(l[i]*r[j]for i in range(9)for j in range(i))
        fallback=[t for t in ts if t['left_doc_id']!=t['right_doc_id']and max(proxy(t),1-proxy(t))<threshold]
        ids={t['task_id']for t in fallback}
        pred=lambda t:0. if t['left_doc_id']==t['right_doc_id']else(pair[t['task_id']]if t['task_id']in ids else proxy(t))
        setup=sum(build[d]for d in {t['left_doc_id']for t in ts});baseline=sum(costs[t['task_id']]for t in ts if t['left_doc_id']!=t['right_doc_id'])
        total=setup+sum(costs[t['task_id']]for t in fallback)
        result.append({'cohort':cohort,'reference_available':len(known),'missing_labels':64-len(known),'frozen_threshold':threshold,'fallback_pairs':len(fallback),
                       'direct_pair_quality':summary([0. if t['left_doc_id']==t['right_doc_id']else pair[t['task_id']]for t in known],[t['label_qwen']for t in known]),
                       'scalar_quality':summary([float(expected[t['left_doc_id']]>expected[t['right_doc_id']])for t in known],[t['label_qwen']for t in known]),
                       'cascade_quality':summary([pred(t)for t in known],[t['label_qwen']for t in known]),
                       'construction_input':setup,'cascade_input':total,'baseline_with_same_identity_shortcut':baseline,'input_saving':baseline-total,
                       'scope':'frozen-policy disjoint-record verification; offline replay; correlated pairs and missing labels remain limitations'})
    (out/'analysis.json').write_text(json.dumps({'cohorts':result,'source_sha256':sha(__file__)},indent=2))
    print(json.dumps([{k:v for k,v in r.items()if not k.endswith('_quality')}|{'direct_agreement':r['direct_pair_quality']['agreement'],'scalar_agreement':r['scalar_quality']['agreement'],'cascade_agreement':r['cascade_quality']['agreement']}for r in result],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','analyze']);p.add_argument('root',type=Path);a=p.parse_args();credentials(ROOT)
    if a.action=='prepare':prepare(a.root)
    elif a.action=='run':asyncio.run(execute(a.root/'ordering-more/calls',4))
    else:analyze(a.root)
