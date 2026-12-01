"""D-only conditional predictions and diagnostics; no validation mounts."""
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.metrics import brier_score_loss, log_loss

import lab


def main():
    if not lab.ISOLATED:
        return lab.sandbox([],script='devreport22.py')
    start=time.time(); cpu=time.process_time()
    base={r['id']:r['verdict'] for r in lab.jsonl('/work/baseline.predictions.jsonl')}
    data={}
    for role in ['fit','cal','select']:
        data[role]=[]
        for qid in lab.CFG['operator22']['development_queries']:
            ys={r['id']:r['label'] for r in lab.jsonl(f'/inputs/Q{qid:03d}-{role}.labels.jsonl')}
            for x in lab.jsonl(f'/inputs/Q{qid:03d}-{role}.jsonl'):
                data[role].append(dict(x,y=ys[x['id']],qwen=base[x['id']]))
    configurations=[]
    for C in lab.CFG['operator22']['lexical_C']:
        model=joblib.load(f'/work/lexical-C{C}.joblib')
        prediction={}
        for role in ['cal','select']:
            prediction[role]=model.predict([r['prompt'] for r in data[role]]).astype(int)
        configurations.append({'C':C,'cal_lexical_errors':int(sum(r['y']!=l for r,l in zip(data['cal'],prediction['cal']))),'predictions':prediction})
    # Deterministic CAL choice; SELECT outcomes do not choose C.
    chosen=min(configurations,key=lambda x:(x['cal_lexical_errors'],x['C']))
    cal=[dict(r,lexical=int(l)) for r,l in zip(data['cal'],chosen['predictions']['cal'])]
    selected=[dict(r,lexical=int(l)) for r,l in zip(data['select'],chosen['predictions']['select'])]
    def posterior(x):
        strata=[('query_joint',[r for r in cal if (r['qid'],r['lexical'],r['qwen'])==(x['qid'],x['lexical'],x['qwen'])]),('pooled_joint',[r for r in cal if (r['lexical'],r['qwen'])==(x['lexical'],x['qwen'])]),('pooled_qwen',[r for r in cal if r['qwen']==x['qwen']]),('global',cal)]
        for name,rows in strata:
            groups=len({g for r in rows for g in r['groups']})
            if groups>=30 or name=='global':
                n=len(rows); k=sum(r['y'] for r in rows)
                return (k+1)/(n+2),name,n,groups
    posterior_rows=[posterior(x) for x in selected]
    p=np.array([r[0] for r in posterior_rows]); y=np.array([r['y'] for r in selected]); b=np.array([r['qwen'] for r in selected])
    error_risk=np.where(b==1,1-p,p)
    order=sorted(range(len(selected)),key=lambda i:(-error_risk[i],selected[i]['id']))
    regimes=[]
    for fraction in lab.CFG['operator22']['review_fractions']:
        n=int(np.floor(fraction*len(selected)))
        indices=order[:n]
        regimes.append({'fraction':fraction,'review_count':n,'predicted_baseline_errors_in_review':float(error_risk[indices].sum()),'observed_baseline_errors_in_review':int((b[indices]!=y[indices]).sum()),'observed_unreviewed_errors':int((b[order[n:]]!=y[order[n:]]).sum()),'cost_scope':'predicted work counts; no measured end-to-end strategy time yet'})
    by_task=[]
    for role,rows in data.items():
        for qid in lab.CFG['operator22']['development_queries']:
            q=[r for r in rows if r['qid']==qid]
            by_task.append({'role':role,'qid':qid,'n':len(q),'positive':sum(r['y'] for r in q),'FP':sum(r['qwen']==1 and r['y']==0 for r in q),'FN':sum(r['qwen']==0 and r['y']==1 for r in q),'groups':len({g for r in q for g in r['groups']})})
    errors=b!=y
    disagreement=np.array([r['lexical']!=r['qwen'] for r in selected])
    review_file=Path('/work/review22.predictions.jsonl')
    review={r['id']:r['verdict'] for r in lab.jsonl(review_file)} if review_file.exists() else {}
    review_complete=all(r['id'] in review for r in cal+selected)
    if review_complete:
        for regime in regimes:
            idx=order[:regime['review_count']]
            output=b.copy()
            for i in idx:
                # Candidate's first 9B output is already paid and retained, never a gold fallback.
                value=review[selected[i]['id']]
                output[i]=b[i] if value is None else value
            regime.update({'FP':int(((output==1)&(y==0)).sum()),'FN':int(((output==0)&(y==1)).sum()),'loss_delta':float(((output!=y).sum()-errors.sum())/len(y)),'review_unresolved':sum(review[selected[i]['id']] is None for i in idx),'fallback':'retain already paid first 9B answer if review unresolved'})
    result={'stage':'D-only; not frozen validation','C_selection_rule':'min CAL lexical errors, then smaller C; no SELECT labels in parameter choice','cal_config_errors':[{k:v for k,v in c.items() if k!='predictions'} for c in configurations],'chosen_C':chosen['C'],'baseline_by_task':by_task,'select':{'n':len(y),'baseline_errors':int(errors.sum()),'disagreement_fraction':float(disagreement.mean()),'error_capture':float((errors & disagreement).sum()/errors.sum()) if errors.sum() else None,'Brier':float(brier_score_loss(y,p)),'log_loss':float(log_loss(y,p,labels=[0,1])),'predicted_baseline_errors':float(error_risk.sum()),'actual_baseline_errors':int(errors.sum()),'posterior_support_sources':{name:sum(r[1]==name for r in posterior_rows) for name in {r[1] for r in posterior_rows}},'review_regimes':regimes},'review_complete':review_complete,'CPU_core_seconds':time.process_time()-cpu,'wall_seconds':time.time()-start,'limitations':['No final noninferiority or cost claim.','Q063 has only 15 CAL and 17 SELECT entities; pair count is not independent support.','Beta means are calibrated frequency estimates, not independent-pair uncertainty bounds.','Component timing cannot be called measured end-to-end cost.']}
    lab.dump('/work/operator22-D-report.json',result)
    print(json.dumps(result,ensure_ascii=False))
    if review_complete:
        from profile22 import main as profile
        profile()


if __name__=='__main__':main()
