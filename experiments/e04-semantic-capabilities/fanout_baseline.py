"""Strong noul baseline on the same enumeration candidate blocks.

Share rules and predicate, isolate each candidate in its own question branch.
This is a different evidence layout and is measured rather than assumed equal.
"""
import argparse
import asyncio
import json
from pathlib import Path

from api import credentials,execute,freeze,sha
from analyze import read_run,usage
from decision import binary_questions
from metrics import summary

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','analyze']);p.add_argument('root',type=Path)
    a=p.parse_args();credentials(ROOT);out=a.root/'decision-fanout-control'
    if a.action=='run':asyncio.run(execute(out,4));return
    tasks={t['task_id']:t for t in json.loads((a.root/'tasks.json').read_text())}
    if a.action=='prepare':
        source=json.loads((a.root/'decision-choice/plan.json').read_text());plan=[]
        for row in source:
            m=row['metadata']
            if m['size']!=8 or not m['allow_none']or m['permutation']!=0:continue
            mapping=m['mapping'];first=tasks[next(iter(mapping.values()))]
            questions={}
            for key,tid in mapping.items():
                q=binary_questions(tasks[tid])['noul_aligned']
                q['instructions']='Evaluate [Condition] for this record under [Rules].\n\n[Record Fields]\n'+tasks[tid]['left_text']
                questions[key]=q
            payload={'model':row['payload']['model'],'input':'[Rules]\n'+first['rules']+'\n\n[Condition]\n'+first['condition'],'questions':questions}
            plan.append({'kind':'decision','endpoint':row['endpoint'],'metadata':{'query_id':m['query_id'],'block':m['block'],'mode':'fanout_shared_rules','mapping':mapping},'payload':payload})
        freeze(out,plan,{'purpose':'strong shared-rule noul baseline for adaptive enumeration; same candidate identities, permitted fields and evidence policy',
                        'tasks_sha256':sha(a.root/'tasks.json'),'source_choice_plan_sha256':sha(a.root/'decision-choice/plan.json')})
    else:
        _,rows,_=read_run(a.root,'decision-fanout-control');result=[]
        for qid in [0,7,30,49]:
            rs=[r for r in rows.values()if r['metadata']['query_id']==qid]
            preds={tid:r['parsed'][key]for r in rs for key,tid in r['metadata']['mapping'].items()}
            result.append({'query_id':qid,'calls':len(rs),'input_tokens':sum(usage(r)['input']for r in rs),
                           'quality':summary(list(preds.values()),[tasks[k]['label_qwen']for k in preds])})
        (out/'analysis.json').write_text(json.dumps({'queries':result,'source_sha256':sha(__file__)},indent=2))
        print(json.dumps([{k:v for k,v in r.items()if k!='quality'}|{'agreement':r['quality']['agreement']}for r in result],indent=2))


if __name__=='__main__':main()
