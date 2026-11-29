"""Optimized noul baseline for ordering: share Left and rules, skip self pairs."""
import argparse
import asyncio
import json
import os
from pathlib import Path

from api import credentials,execute,freeze,sha
from analyze import read_run,usage
from decision import binary_questions
from metrics import summary

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','analyze']);p.add_argument('root',type=Path)
    a=p.parse_args();credentials(ROOT);out=a.root/'decision-ordering-fanout'
    if a.action=='run':asyncio.run(execute(out,4));return
    tasks=json.loads((a.root/'ordering/tasks.json').read_text())+json.loads((a.root/'ordering-more/tasks.json').read_text())
    for t in tasks:t['cohort']=str(t['cohort'])
    if a.action=='prepare':
        model=os.environ.get('GEMINI_DECISION_MODEL','gemini-decision-1');endpoint=os.environ.get('GEMINI_DECISION_ENDPOINT','https://generativelanguage.googleapis.com/v1beta/decisions')
        plan=[]
        for cohort in sorted({t['cohort']for t in tasks}):
            ts=[t for t in tasks if t['cohort']==cohort]
            for left in sorted({t['left_doc_id']for t in ts}):
                group=[t for t in ts if t['left_doc_id']==left and t['right_doc_id']!=left]
                first=group[0];common=first['content'].split('[Right Record',1)[0].rstrip()
                questions={};mapping={}
                for i,t in enumerate(group):
                    key=f'opt_{i:02d}';mapping[key]=t['task_id']
                    right='[Right Record'+t['content'].split('[Right Record',1)[1]
                    q=binary_questions(t)['noul_aligned']
                    q['instructions']='Under the shared rules, evaluate [Condition] for the shared individual Left Record and this individual Right Record. Preserve the p1/p2 binding.\n\n'+right
                    questions[key]=q
                plan.append({'kind':'decision','endpoint':endpoint,'metadata':{'cohort':cohort,'left_doc_id':left,'mode':'shared_left_noul','mapping':mapping},
                             'payload':{'model':model,'input':'[Rules]\n'+first['rules']+'\n\n'+common,'questions':questions}})
        freeze(out,plan,{'purpose':'strong ordering baseline; share Left/predicate/rules, keep Right records in isolated question branches',
                        'self_identity_rule':'same shortcut as both existing cost comparisons; no diagonal model work',
                        'input_hashes':[sha(a.root/'ordering/tasks.json'),sha(a.root/'ordering-more/tasks.json')]})
    else:
        _,rows,_=read_run(a.root,'decision-ordering-fanout');result=[]
        for cohort in sorted({t['cohort']for t in tasks}):
            ts=[t for t in tasks if t['cohort']==cohort];rs=[r for r in rows.values()if r['metadata']['cohort']==cohort]
            pred={tid:r['parsed'][k]for r in rs for k,tid in r['metadata']['mapping'].items()}
            for t in ts:
                if t['left_doc_id']==t['right_doc_id']:pred[t['task_id']]=0.
            known=[t for t in ts if t['label_qwen']is not None and t['task_id']in pred]
            result.append({'cohort':cohort,'calls':len(rs),'input_tokens':sum(usage(r)['input']for r in rs),
                           'quality':summary([pred[t['task_id']]for t in known],[t['label_qwen']for t in known])})
        (out/'analysis.json').write_text(json.dumps({'cohorts':result,'source_sha256':sha(__file__)},indent=2))
        print(json.dumps([{k:v for k,v in r.items()if k!='quality'}|{'agreement':r['quality']['agreement']}for r in result],indent=2))


if __name__=='__main__':main()
