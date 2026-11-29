"""Adaptive Choice-with-none enumeration on the same frozen candidate blocks.

Selection decisions use only model responses. Optional noul verification is
evaluated later as an explicitly modeled replay, never as free online work.
"""
import argparse
import asyncio
import datetime
import json
from pathlib import Path

from api import credentials,execute,freeze,sha

ROOT=Path(__file__).resolve().parents[2]


async def main(root):
    output=root/'choice-enumeration';output.mkdir(parents=True,exist_ok=False)
    source=json.loads((root/'decision-choice/plan.json').read_text())
    originals=[r for r in source if r['metadata']['size']==8 and r['metadata']['allow_none'] and r['metadata']['permutation']==0]
    groups=[]
    for i,row in enumerate(originals):
        item=json.loads(json.dumps(row));item.pop('request_id',None)
        groups.append({'group_id':i,'item':item,'selected':[],'stopped_by_none':False,'done':False})
    (output/'manifest.json').write_text(json.dumps({'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                                  'source_plan_sha256':sha(root/'decision-choice/plan.json'),
                                                  'policy':'choose best or none; remove selected candidate; stable remaining keys; stop on none or empty; max eight calls per group',
                                                  'groups':len(groups),'code_sha256':sha(__file__),
                                                  'reference_use':'no labels or noul outputs enter adaptive selection'},indent=2))
    for step in range(8):
        requests=[]
        for group in groups:
            if group['done']:continue
            item=json.loads(json.dumps(group['item']))
            item['metadata'].update(group_id=group['group_id'],step=step,mode='choice_enumeration')
            requests.append(item)
        if not requests:break
        directory=output/f'round-{step:02d}'
        freeze(directory,requests,{'policy_manifest_sha256':sha(output/'manifest.json'),'adaptive_step':step})
        await execute(directory,4)
        plan={r['request_id']:r for r in json.loads((directory/'plan.json').read_text())}
        rows=[json.loads(s)for s in (directory/'responses.jsonl').read_text().splitlines()]
        for row in rows:
            m=plan[row['request_id']]['metadata'];group=next(g for g in groups if g['group_id']==m['group_id'])
            if 'error_type'in row:
                group['done']=True;group['error']=row['error_type'];continue
            probs=row['parsed']['selection'];winner=max(probs,key=lambda k:(probs[k],-list(sorted(probs)).index(k)))
            if winner=='opt_99':
                group['stopped_by_none']=True;group['done']=True
            else:
                tid=group['item']['metadata']['mapping'].pop(winner)
                group['selected'].append(tid)
                group['item']['payload']['questions']['selection']['criteria'].pop(winner)
                if not group['item']['metadata']['mapping']:group['done']=True
        (output/'state.json').write_text(json.dumps(groups,ensure_ascii=False,indent=2))
        print(json.dumps({'round':step,'active_groups':sum(not g['done']for g in groups),'selected':sum(len(g['selected'])for g in groups)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();credentials(ROOT);asyncio.run(main(a.root))
