"""Frozen-policy primitives: no label or baseline-prediction argument."""
import math


def plan(rows, lexical, scores, profile, threshold, fraction):
    if not 0 <= fraction <= 1:raise ValueError('fraction must be in [0,1]')
    if len(rows)!=len(lexical):raise ValueError('lexical coverage mismatch')
    if any(any(k in r for k in ['y','label','gold','qwen']) for r in rows):
        raise ValueError('runtime policy must not receive labels or free 9B outputs')
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('duplicate identities')
    result=[]
    for r,l in zip(rows,lexical):
        score=scores[r['id']]['score']
        bge=None if score is None else int(score>=threshold)
        keys=[f"query:{r['qid']}:{int(l)}:{bge}",f"joint:{int(l)}:{bge}",f"lex:{int(l)}",'global']
        key=next((key for key in keys if key in profile and profile[key]['eligible']),None)
        forced=score is None or key is None
        p=.5 if key is None else profile[key]['P_positive']
        qwen_risk=.5 if key is None else profile[key]['P_9B_error']
        result.append({'id':r['id'],'qid':r['qid'],'prediction':None if forced else int(p>=.5),'route_9B':forced,'source':key,'forced':forced,'priority':min(p,1-p)-qwen_risk})
    # Every task gets its own declared budget. No cross-query transfer of review slots.
    for qid in sorted({r['qid'] for r in rows}):
        indices=[i for i,r in enumerate(rows) if r['qid']==qid]
        forced=sum(result[i]['forced'] for i in indices)
        remaining=max(0,math.floor(fraction*len(indices))-forced)
        order=sorted([i for i in indices if not result[i]['forced']],key=lambda i:(-result[i]['priority'],rows[i]['id']))
        for i in order[:remaining]:result[i].update(route_9B=True,prediction=None)
    return result
