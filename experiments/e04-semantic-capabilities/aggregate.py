"""Set-level materialization and existential block screening, distinct from Map.

Two fixed groups of four cohort records. A negative block would prune all
16 ordered pairs; quality is checked against the exact frozen pair labels.
"""
import argparse
import asyncio
import json
import os
import re
from pathlib import Path

from api import credentials,digest,execute,freeze,sha

ROOT=Path(__file__).resolve().parents[2]


def groups_for(root):
    views=json.loads((root/'views.json').read_text())
    by_fields={}
    for v in views:by_fields.setdefault(tuple(v['fields']),[]).append(v)
    groups={}
    for fields,rows in by_fields.items():
        rows.sort(key=lambda r:r['doc_id'])
        for start in [0,4]:
            members=rows[start:start+4]
            key=digest({'fields':fields,'members':[r['view_id'] for r in members]})
            groups[key]={'group_id':key,'fields':fields,'members':members,
                         'text':'\n\n'.join(f"[Record {r['doc_id']}]\n{r['text']}" for r in members)}
    return groups


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('root',type=Path)
    p.add_argument('phase',choices=['build','screen']);a=p.parse_args();credentials(ROOT)
    out=a.root/('aggregate-'+a.phase)
    if a.action=='run':
        asyncio.run(execute(out,4,timeout=180));return
    groups=groups_for(a.root)
    plan=[]
    if a.phase=='build':
        for gid,g in groups.items():
            plan.append({'kind':'llm','endpoint':'http://127.0.0.1:30001/v1/chat/completions',
                         'metadata':{'group_id':gid,'mode':'aggregate_build','members':[r['doc_id'] for r in g['members']]},
                         'payload':{'model':'qwen3.8-27b','temperature':0.,'max_tokens':320,
                                    'chat_template_kwargs':{'enable_thinking':False},
                                    'messages':[{'role':'system','content':'Summarize this SET of product records in at most 100 English words. State which roles, materials, uses, compatibility and distinctive facts are explicitly represented in the set. Do not invent facts, combine facts into a fictitious member, or decide any query. Output only JSON with one string field summary. This is a lossy set-level summary, not per-record reconstruction.'},
                                                {'role':'user','content':g['text']}]}})
    else:
        build_plan={r['request_id']:r for r in json.loads((a.root/'aggregate-build/plan.json').read_text())}
        summaries={}
        for row in map(json.loads,(a.root/'aggregate-build/responses.jsonl').read_text().splitlines()):
            if 'error_type'in row:continue
            content=row['response']['choices'][0]['message'].get('content') or ''
            match=re.search(r'\{.*\}',content,re.S)
            if match:
                try:summaries[build_plan[row['request_id']]['metadata']['group_id']]=json.loads(match.group())['summary']
                except (ValueError,KeyError):pass
        if set(summaries)!=set(groups):raise ValueError('Missing aggregate summaries; no silent substitution')
        tasks=json.loads((a.root/'tasks.json').read_text())
        model=os.environ.get('GEMINI_DECISION_MODEL','gemini-decision-1')
        endpoint=os.environ.get('GEMINI_DECISION_ENDPOINT','https://generativelanguage.googleapis.com/v1beta/decisions')
        for qid in sorted({t['query_id'] for t in tasks if t['op']=='join'}):
            ts=[t for t in tasks if t['query_id']==qid]
            lookup={(t['left_doc_id'],t['right_doc_id']):t for t in ts}
            fieldview_ids={t['left_view_id'] for t in ts}
            gs=[g for g in groups.values() if set(r['view_id'] for r in g['members'])<=fieldview_ids]
            for left in gs:
                for right in gs:
                    pairs=[lookup[l['doc_id'],r['doc_id']] for l in left['members'] for r in right['members']]
                    for layout in ['raw','aggregate']:
                        ltext=left['text'] if layout=='raw' else summaries[left['group_id']]
                        rtext=right['text'] if layout=='raw' else summaries[right['group_id']]
                        inp=f"[Pair Condition]\n{ts[0]['condition']}\n\n[Left Set]\n{ltext}\n\n[Right Set]\n{rtext}"
                        instructions=ts[0]['rules']+'\nDetermine whether there EXISTS at least one ordered (Left member, Right member) pair satisfying [Pair Condition]. Respect member identities and roles. Do not combine facts from separate members into a fictitious match. Missing evidence does not establish a relationship.'
                        question={'type':'noul','instructions':instructions,
                                  'criteria':{'true_description':'At least one actual ordered member pair satisfies the original condition.',
                                              'false_description':'No member pair is established to satisfy the condition.'}}
                        plan.append({'kind':'decision','endpoint':endpoint,
                                     'metadata':{'query_id':qid,'mode':'aggregate_screen_'+layout,'left_group':left['group_id'],'right_group':right['group_id'],
                                                  'task_ids':[t['task_id'] for t in pairs],
                                                  'reference_any':max(t['label_qwen'] for t in pairs)},
                                     'payload':{'model':model,'input':inp,'questions':{'exists':question}}})
    freeze(out,plan,{'purpose':'set-level materialization and existential coarse screening, not exact join reconstruction',
                    'tasks_sha256':sha(a.root/'tasks.json'),'groups':groups,
                    'note':'reference_any is evaluation metadata only; never inserted into payload; threshold fixed at 0.5'})
    print(json.dumps({'phase':a.phase,'requests':len(plan)}))


if __name__=='__main__':main()
