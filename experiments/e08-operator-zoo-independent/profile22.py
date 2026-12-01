"""Fit joint upgrade/fallback/workload models only on D-cal, check D-select."""
from collections import defaultdict
from pathlib import Path
import json

import joblib
import numpy as np
from scipy.optimize import nnls

import lab
from uncertainty import paired_intervals


def main():
    if not lab.ISOLATED:
        return lab.sandbox([],script='profile22.py')
    root=Path('/work')
    dev=json.loads((root/'operator22-D-report.json').read_text())
    if not dev['review_complete']:
        raise RuntimeError('conditional upgrade profile requires complete D review observations')
    chosen=dev['chosen_C']
    model=joblib.load(root/f'lexical-C{chosen}.joblib')
    baseline={r['id']:r['verdict'] for r in lab.jsonl(root/'baseline.predictions.jsonl')}
    review={r['id']:r['verdict'] for r in lab.jsonl(root/'review22.predictions.jsonl')}
    attempts=defaultdict(list)
    for r in lab.jsonl(root/'review22.attempts.jsonl'):
        attempts[r['id']].append(r)
    roles={}
    for role in ['cal','select']:
        rows=[]
        for qid in lab.CFG['operator22']['development_queries']:
            ys={r['id']:r['label'] for r in lab.jsonl(f'/inputs/Q{qid:03d}-{role}.labels.jsonl')}
            rows.extend(dict(r,y=ys[r['id']]) for r in lab.jsonl(f'/inputs/Q{qid:03d}-{role}.jsonl'))
        lexical=model.predict([r['prompt'] for r in rows])
        for r,l in zip(rows,lexical):
            r.update(lexical=int(l),baseline=baseline[r['id']],review=review[r['id']],attempts=len(attempts[r['id']]))
            r['output']=r['baseline'] if r['review'] is None else r['review']
            r['base_error']=int(r['baseline']!=r['y'])
            r['upgrade_error']=int(r['output']!=r['y'])
            r['unresolved']=int(r['review'] is None)
            for field in ['prompt_tokens','completion_tokens']:
                r[field]=sum(a.get('response',{}).get('usage',{}).get(field,0) for a in attempts[r['id']])
        roles[role]=rows
    def keys(r):
        return [f"query:{r['qid']}:{r['lexical']}:{r['baseline']}",f"joint:{r['lexical']}:{r['baseline']}",f"baseline:{r['baseline']}",'global']
    cells=defaultdict(list)
    for r in roles['cal']:
        for key in keys(r):cells[key].append(r)
    profile={}
    for key,rows in cells.items():
        groups=len({g for r in rows for g in r['groups']})
        n=len(rows)
        profile[key]={'n':n,'groups':groups,'eligible':groups>=30,'P_gold_positive':(sum(r['y'] for r in rows)+1)/(n+2),'P_baseline_error':(sum(r['base_error'] for r in rows)+1)/(n+2),'P_upgrade_error_including_fallback':(sum(r['upgrade_error'] for r in rows)+1)/(n+2),'P_review_unresolved':(sum(r['unresolved'] for r in rows)+1)/(n+2),'mean_attempts':float(np.mean([r['attempts'] for r in rows])),'mean_prompt_tokens_all_attempts':float(np.mean([r['prompt_tokens'] for r in rows])),'mean_completion_tokens_all_attempts':float(np.mean([r['completion_tokens'] for r in rows]))}
    selected=roles['select']
    predictions=[]
    for r in selected:
        key=next(k for k in keys(r) if k in profile and (profile[k]['eligible'] or k=='global'))
        predictions.append(dict(profile[key],source=key))
    order=sorted(range(len(selected)),key=lambda i:(-predictions[i]['P_baseline_error'],selected[i]['id']))
    regimes=[]
    for frac in lab.CFG['operator22']['review_fractions']:
        chosen_indices=set(order[:int(np.floor(frac*len(selected)))])
        outputs=[r['output'] if i in chosen_indices else r['baseline'] for i,r in enumerate(selected)]
        selected_rows=[r for i,r in enumerate(selected) if i in chosen_indices]
        ci=paired_intervals([r['groups'] for r in selected],[r['y'] for r in selected],[r['baseline'] for r in selected],outputs)
        per_query={}
        for qid in lab.CFG['operator22']['development_queries']:
            idx=[i for i,r in enumerate(selected) if r['qid']==qid]
            per_query[str(qid)]=paired_intervals([selected[i]['groups'] for i in idx],[selected[i]['y'] for i in idx],[selected[i]['baseline'] for i in idx],[outputs[i] for i in idx])
        regimes.append({'fraction':frac,'review_count':len(selected_rows),'predicted_unresolved':sum(predictions[i]['P_review_unresolved'] for i in chosen_indices),'observed_unresolved':sum(r['unresolved'] for r in selected_rows),'predicted_attempts':sum(predictions[i]['mean_attempts'] for i in chosen_indices),'observed_attempts':sum(r['attempts'] for r in selected_rows),'predicted_final_errors':sum(predictions[i]['P_upgrade_error_including_fallback'] if i in chosen_indices else predictions[i]['P_baseline_error'] for i in range(len(selected))),'observed_final_errors':sum(r['y']!=o for r,o in zip(selected,outputs)),'predicted_review_output_tokens':sum(predictions[i]['mean_completion_tokens_all_attempts'] for i in chosen_indices),'observed_review_output_tokens':sum(r['completion_tokens'] for r in selected_rows),'uncertainty':ci,'per_query_uncertainty':per_query,'cost_scope':'offline policy replay with measured component outputs; not measured end-to-end execution'})
    # Calibrate wall-time model on complete, exclusively CAL input chunks. No SELECT fitting.
    # The runner schedules 64 identities per chunk, with at most 8 outstanding requests.
    schedule=[]
    for qid in lab.CFG['operator22']['development_queries']:
        for role in ['cal','select']:
            schedule.extend(r for r in roles[role] if r['qid']==qid)
    bucket={r['id']:i//64 for i,r in enumerate(schedule)}
    chunk_rows=defaultdict(list)
    for r in schedule:chunk_rows[bucket[r['id']]].append(r)
    measured=[]
    for chunk,rows in chunk_rows.items():
        obs=[a for r in rows for a in attempts[r['id']]]
        duration=max(a['started_at']+a['wall_seconds'] for a in obs)-min(a['started_at'] for a in obs)
        measured.append({'chunk':chunk,'roles':sorted({r['role'] for r in rows}),'features':[sum(r['attempts'] for r in rows),sum(r['prompt_tokens'] for r in rows),sum(r['completion_tokens'] for r in rows)],'wall_seconds':duration})
    train=[x for x in measured if x['roles']==['cal']]
    test=[x for x in measured if x['roles']==['select']]
    cost={'unit':'exclusive service active wall seconds, initialization excluded','fit_scope':'complete CAL-only 64-identity chunks','chunks':measured,'limitations':['Observed token features are an ex-post cost diagnostic; a deployment prediction must use CAL-estimated output lengths.','No measured end-to-end strategy costs or cost intervals yet.']}
    if len(train)>=3 and test:
        a=np.array([x['features'] for x in train],dtype=float)
        scale=np.maximum(a.max(axis=0),1)
        coef,_=nnls(a/scale,np.array([x['wall_seconds'] for x in train]))
        coef=coef/scale
        predicted=np.array([np.dot(x['features'],coef) for x in test])
        actual=np.array([x['wall_seconds'] for x in test])
        cost.update(coefficients=coef.tolist(),train_chunks=len(train),test_chunks=len(test),test_MAE_seconds=float(np.abs(actual-predicted).mean()),test_MAPE=float(np.mean(np.abs(actual-predicted)/actual)),test_predicted=predicted.tolist(),test_actual=actual.tolist())
    lab.dump(root/'operator22-conditional-profile.json',{'fitted_on':'D-cal only','C':chosen,'profile':profile,'select_regimes':regimes,'cost_model':cost,'uncertainty_limitations':['Bootstrap conditional on CAL profile; does not include profile estimation variance.','Per-query Q063 has only 17 SELECT entities; no formal noninferiority guarantee.','Replay outcomes and measured components do not prove real cost savings.']})
    print(json.dumps({'conditional_profile_complete':True,'profile_cells':len(profile),'regimes':len(regimes),'cal_review_unresolved':sum(r['unresolved'] for r in roles['cal']),'select_review_unresolved':sum(r['unresolved'] for r in selected)}))


if __name__=='__main__':main()
