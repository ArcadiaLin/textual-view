"""Scalarize Q64 and test on a disjoint record cohort, with measured fallback.

A degree score and probability of a binary 'detailed' event are distinct
representations. Their pairwise predictions are tested, never presumed equal.
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from api import credentials,execute,freeze,sha
from decision import binary_questions
from prepare import E2,field_text
from metrics import summary

sys.path.insert(0,str(E2/'src'))
from prompts import SYSTEM_PROMPT_JOIN,build_join_prompt

ROOT=Path(__file__).resolve().parents[2]
LEVELS=['No usable product description.',
        'Only a generic name or vague marketing claim.',
        'Basic product identity and one simple attribute.',
        'A few concrete attributes or uses, with limited specifics.',
        'Several specific attributes, uses or construction details.',
        'Multiple explicit specifications such as quantities, dimensions, material types or model compatibility.',
        'Extensive varied concrete specifications and specific supported uses.',
        'Very extensive technical detail across specifications, construction, usage and compatibility.',
        'Exceptionally comprehensive and precise technical description covering nearly all relevant dimensions.']


def prepare(root):
    out=root/'ordering';out.mkdir(parents=True,exist_ok=False)
    source=json.loads((root/'tasks.json').read_text())
    old=[t for t in source if t['query_id']==64]
    old_ids={t['left_doc_id']for t in old}
    table=pd.read_parquet(E2/'data/slices/products_sf100.parquet')
    eligible=[i for i in range(len(table))if str(table.iloc[i].doc_id)not in old_ids]
    selected=sorted(np.random.default_rng(20261130).choice(eligible,8,replace=False).tolist())
    raw_query=json.loads((root/'manifest.json').read_text())['queries']['64']
    new=[]
    for number,(i,j)in enumerate((i,j)for i in selected for j in selected):
        l,r=table.iloc[i],table.iloc[j];user=build_join_prompt(raw_query,l,r)
        new.append({'task_id':f'order_new_{number:03d}','query_id':64,'left_doc_id':str(l.doc_id),'right_doc_id':str(r.doc_id),
                    'left_text':field_text(l,['description_json']),'right_text':field_text(r,['description_json']),
                    'content':user.split('[Task]',1)[0].rstrip(),'rules':SYSTEM_PROMPT_JOIN.split('4. Keep your reasoning',1)[0].strip(),
                    'label_qwen':None,'cohort':'verification'})
    wanted={(t['left_doc_id'],t['right_doc_id']):t for t in new}
    path=E2/'outputs/raw/Q064.jsonl';size=path.stat().st_size
    fingerprint=json.loads((E2/'outputs/raw/run_manifest.json').read_text())['run_fingerprint']
    with path.open('rb')as f:
        remaining=size
        while remaining:
            line=f.readline(remaining);remaining-=len(line)
            if not line.endswith(b'\n'):continue
            try:r=json.loads(line)
            except ValueError:continue
            key=r.get('left_doc_id'),r.get('right_doc_id')
            if key in wanted and r.get('query_id')==64 and r.get('run_fingerprint')==fingerprint and r.get('verdict')in [0,1]:wanted[key]['label_qwen']=r['verdict']
    tasks=[{**t,'cohort':'development'}for t in old]+new
    records={t['left_doc_id']:t['left_text']for t in tasks}
    model=os.environ.get('GEMINI_DECISION_MODEL','gemini-decision-1')
    endpoint=os.environ.get('GEMINI_DECISION_ENDPOINT','https://generativelanguage.googleapis.com/v1beta/decisions')
    plan=[]
    for doc,text in records.items():
        for mode in ['detail_score','detail_noul']:
            q={'type':'score','instructions':'Rate how detailed and specific the supplied product description itself is. Use the same fixed rubric for every record. Do not assess quality, usefulness or product relevance.','criteria':LEVELS}if mode=='detail_score'else{
                'type':'noul','instructions':'Does this product description provide detailed and specific information beyond generic marketing? Judge only supplied text.',
                'criteria':{'true_description':'The description is detailed and specific.','false_description':'The description is not detailed and specific.'}}
            plan.append({'kind':'decision','endpoint':endpoint,'metadata':{'doc_id':doc,'mode':mode},
                         'payload':{'model':model,'input':text,'questions':{'detail':q}}})
    for t in new:
        plan.append({'kind':'decision','endpoint':endpoint,'metadata':{'task_id':t['task_id'],'mode':'pair_noul'},
                     'payload':{'model':model,'input':t['content'],'questions':{'noul_aligned':binary_questions(t)['noul_aligned']}}})
    (out/'tasks.json').write_text(json.dumps(tasks,ensure_ascii=False,indent=2))
    freeze(out/'calls',plan,{'purpose':'Q64 scalarization, disjoint-record verification; post-hoc research hypothesis from the capability exploration',
                            'tasks_sha256':sha(out/'tasks.json'),'score_levels':LEVELS,'gate_grid':[.5,.6,.7,.8,.9,.95,.99],
                            'gate_rule':'choose lowest fixed threshold with development accepted-pair empirical error <=5%; else abstain everywhere',
                            'confidence_note':'independent rubric-distribution product is a proxy, not calibrated pair probability',
                            'reference_snapshot_bytes':size,'reference_snapshot_sha256':sha(path),
                            'missing_verification_labels':sum(t['label_qwen']is None for t in new),
                            'reference_policy':'Keep predetermined cohort; evaluate quality only on available frozen labels, never resample or impute missing labels.',
                            'identity_rule':'same source record is never more detailed than itself; apply to both compared plans'})


def analyze(root):
    from analyze import read_run,usage
    out=root/'ordering';tasks=json.loads((out/'tasks.json').read_text())
    _,rows,_=read_run(out,'calls')
    values={};probs={};construction={};pair={};pair_cost={}
    for row in rows.values():
        m=row['metadata'];p=row['parsed']
        if m['mode']=='pair_noul':pair[m['task_id']]=p['noul_aligned'];pair_cost[m['task_id']]=usage(row)['input']
        else:
            key=m['mode'],m['doc_id'];construction[key]=usage(row)['input']
            if m['mode']=='detail_score':
                values[key]=p['detail']['score']
                raw=p['detail']['probabilities'];probs[m['doc_id']]=[float(raw[str(i)])for i in range(9)]
            else:values[key]=p['detail']
    _,base,_=read_run(root,'decision-base')
    b={r['metadata']['task_id']:r for r in base.values()}
    a=json.loads((root/'analysis.json').read_text());offsets={(r['query_id'],r['mode']):r['minimum']for r in a['cost']['single_primitive_offset_checks']if r['constant']}
    for t in tasks:
        if t['cohort']=='development':pair[t['task_id']]=b[t['task_id']]['parsed']['noul_aligned'];pair_cost[t['task_id']]=usage(b[t['task_id']])['input']-offsets[64,'noul_aligned']
    report=[]
    for mode in ['detail_score','detail_noul','length']:
        def prediction(t):
            if mode=='length':return float(len(t['left_text'])>len(t['right_text']))
            return float(values[mode,t['left_doc_id']]>values[mode,t['right_doc_id']])
        for cohort in ['development','verification']:
            ts=[t for t in tasks if t['cohort']==cohort and t['label_qwen']is not None]
            report.append({'mode':mode,'cohort':cohort,'quality':summary([prediction(t)for t in ts],[t['label_qwen']for t in ts]),
                           'construction_input':0 if mode=='length'else sum(construction[mode,d]for d in {t['left_doc_id']for t in ts})})
    def proxy(t):
        if t['left_doc_id']==t['right_doc_id']:return 0.
        left,right=probs[t['left_doc_id']],probs[t['right_doc_id']]
        return sum(left[i]*right[j]for i in range(9)for j in range(i))
    thresholds=[]
    for threshold in [.5,.6,.7,.8,.9,.95,.99]:
        ts=[t for t in tasks if t['cohort']=='development'and t['left_doc_id']!=t['right_doc_id']]
        accepted=[t for t in ts if max(proxy(t),1-proxy(t))>=threshold]
        errors=sum((proxy(t)>=.5)!=t['label_qwen']for t in accepted)
        thresholds.append({'threshold':threshold,'accepted':len(accepted),'errors':errors,'error_rate':errors/len(accepted)if accepted else None})
    feasible=[r for r in thresholds if r['accepted']and r['error_rate']<=.05]
    chosen=min(feasible,key=lambda r:r['threshold'])['threshold']if feasible else 1.01
    cascades=[]
    for cohort in ['development','verification']:
        ts=[t for t in tasks if t['cohort']==cohort]
        nonself=[t for t in ts if t['left_doc_id']!=t['right_doc_id']]
        fallback=[t for t in nonself if max(proxy(t),1-proxy(t))<chosen]
        fallback_ids={t['task_id']for t in fallback}
        pred=[0. if t['left_doc_id']==t['right_doc_id']else (pair[t['task_id']]if t['task_id']in fallback_ids else proxy(t))for t in ts]
        build=sum(construction['detail_score',d]for d in {t['left_doc_id']for t in ts})
        cost=build+sum(pair_cost[t['task_id']]for t in fallback)
        baseline=sum(pair_cost[t['task_id']]for t in nonself)
        known=[i for i,t in enumerate(ts)if t['label_qwen']is not None]
        cascades.append({'cohort':cohort,'threshold':chosen,'nonself_pairs':len(nonself),'fallback_pairs':len(fallback),
                         'missing_reference_labels':len(ts)-len(known),
                         'quality':summary([pred[i]for i in known],[ts[i]['label_qwen']for i in known]),'construction_plus_fallback_input':cost,
                         'pair_baseline_input_with_same_identity_shortcut':baseline,'predicted_input_saving':baseline-cost,
                         'scope':'offline replay of measured scores and pair calls; not an independently timed online benchmark'})
    result={'scalar_results':report,'development_gate_grid':thresholds,'cascades':cascades,
            'assumptions':'Scalar degree is not assumed equivalent to holistic pair comparison. Distribution-product confidence is a proxy. Gate selection is empirical with correlated pairs; no population recall guarantee.',
            'source_sha256':sha(__file__)}
    (out/'analysis.json').write_text(json.dumps(result,indent=2));print(json.dumps({'scalars':[{k:v for k,v in r.items()if k!='quality'}|{'agreement':r['quality']['agreement']}for r in report],'cascades':[{k:v for k,v in r.items()if k!='quality'}|{'agreement':r['quality']['agreement']}for r in cascades]},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','analyze']);p.add_argument('root',type=Path);a=p.parse_args();credentials(ROOT)
    if a.action=='prepare':prepare(a.root)
    elif a.action=='run':asyncio.run(execute(a.root/'ordering/calls',4))
    else:analyze(a.root)
