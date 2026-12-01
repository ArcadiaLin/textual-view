"""D-only evaluation of lexical+BGE commitments with 9B fallback.

This replays paid 9B observations for quality. It never claims those replays
are measured end-to-end strategy execution time.
"""
from pathlib import Path
import json
import time

import joblib
import numpy as np

import lab
from uncertainty import paired_intervals


def main():
    if not lab.ISOLATED:return lab.sandbox([],script='cheap22.py')
    t=time.time();cpu=time.process_time()
    root=Path('/work')
    score={r['id']:r for r in lab.jsonl(root/'bge22.scores.jsonl')}
    base={r['id']:r['verdict'] for r in lab.jsonl(root/'baseline.predictions.jsonl')}
    dev=json.loads((root/'operator22-D-report.json').read_text())
    estimator=joblib.load(root/f"lexical-C{dev['chosen_C']}.joblib")
    rows={}
    for role in ['fit','cal','select']:
        current=[]
        for qid in lab.CFG['operator22']['development_queries']:
            ys={r['id']:r['label'] for r in lab.jsonl(f'/inputs/Q{qid:03d}-{role}.labels.jsonl')}
            for r in lab.jsonl(f'/inputs/Q{qid:03d}-{role}.jsonl'):
                if r['id'] not in score:raise RuntimeError('BGE coverage incomplete')
                current.append(dict(r,y=ys[r['id']],qwen=base[r['id']],score=score[r['id']]['score']))
        predictions=estimator.predict([r['prompt'] for r in current])
        rows[role]=[dict(r,lex=int(l)) for r,l in zip(current,predictions)]
    fit_scores=[r['score'] for r in rows['fit'] if r['score'] is not None]
    # Seven quantiles plus explicit all/none endpoints; CAL labels choose a threshold.
    thresholds=sorted(set([min(fit_scores)-1,max(fit_scores)+1]+np.quantile(fit_scores,[0,.1,.25,.5,.75,.9,1]).tolist()))
    cal=[r for r in rows['cal'] if r['score'] is not None]
    evaluated=[{'threshold':threshold,'CAL_errors':sum(int(r['score']>=threshold)!=r['y'] for r in cal)} for threshold in thresholds]
    threshold=min(evaluated,key=lambda r:(r['CAL_errors'],-r['threshold']))['threshold']
    for rr in rows.values():
        for r in rr:r['bge']=None if r['score'] is None else int(r['score']>=threshold)
    cells={}
    def keys(r):return [f"query:{r['qid']}:{r['lex']}:{r['bge']}",f"joint:{r['lex']}:{r['bge']}",f"lex:{r['lex']}",'global']
    for r in rows['cal']:
        if r['bge'] is None:continue
        for key in keys(r):cells.setdefault(key,[]).append(r)
    profile={}
    for key,rr in cells.items():
        n=len(rr);groups=len({g for r in rr for g in r['groups']})
        profile[key]={'n':n,'groups':groups,'eligible':groups>=30,'P_positive':(sum(r['y'] for r in rr)+1)/(n+2),'P_9B_error':(sum(r['qwen']!=r['y'] for r in rr)+1)/(n+2)}
    selected=rows['select'];predictions=[]
    for r in selected:
        key=next(k for k in keys(r) if k in profile and (profile[k]['eligible'] or k=='global'))
        p=profile[key]['P_positive']
        predictions.append({'source':key,'cheap_output':int(p>=.5),'cheap_risk':min(p,1-p),'qwen_risk':profile[key]['P_9B_error']})
    forced={i for i,r in enumerate(selected) if r['bge'] is None}
    order=sorted([i for i in range(len(selected)) if i not in forced],key=lambda i:(-(predictions[i]['cheap_risk']-predictions[i]['qwen_risk']),selected[i]['id']))
    regimes=[]
    for fraction in lab.CFG['operator22']['review_fractions']:
        idx=forced|set(order[:max(0,int(np.floor(fraction*len(selected)))-len(forced))])
        outputs=[r['qwen'] if i in idx else predictions[i]['cheap_output'] for i,r in enumerate(selected)]
        per_query={}
        for qid in lab.CFG['operator22']['development_queries']:
            ii=[i for i,r in enumerate(selected) if r['qid']==qid]
            per_query[str(qid)]={'FP':sum(outputs[i]==1 and selected[i]['y']==0 for i in ii),'FN':sum(outputs[i]==0 and selected[i]['y']==1 for i in ii),'uncertainty':paired_intervals([selected[i]['groups'] for i in ii],[selected[i]['y'] for i in ii],[selected[i]['qwen'] for i in ii],[outputs[i] for i in ii])}
        regimes.append({'nominal_9B_fraction':fraction,'actual_9B_calls':len(idx),'forced_9B_over_limit':len(forced),'submitted_by_cheap_proxies':len(selected)-len(idx),'predicted_errors':sum(predictions[i]['qwen_risk'] if i in idx else predictions[i]['cheap_risk'] for i in range(len(selected))),'observed_errors':sum(r['y']!=o for r,o in zip(selected,outputs)),'FP':sum(o==1 and r['y']==0 for o,r in zip(outputs,selected)),'FN':sum(o==0 and r['y']==1 for o,r in zip(outputs,selected)),'uncertainty':paired_intervals([r['groups'] for r in selected],[r['y'] for r in selected],[r['qwen'] for r in selected],outputs),'per_query':per_query})
    result={'stage':'D-only quality replay; not frozen validation or measured end-to-end cost','implementation':'CPU lexical + BGE first, paid same 9B for uncertain/over-limit items; no mandatory first 9B proxy','C':dev['chosen_C'],'BGE_threshold_candidates':evaluated,'chosen_BGE_threshold':threshold,'threshold_selection':'D-fit score quantiles, minimum D-cal errors; ties prefer larger threshold','routing':'learned conditional expected-error benefit of 9B; fixed identity order for ties','profile':profile,'regimes':regimes,'cpu_core_seconds':time.process_time()-cpu,'wall_seconds':time.time()-t,'limitations':['BGE raw scores are not probabilities; joint probabilities fitted on D-cal.','All 9B outputs in this D report were paid baseline outputs; runtime savings must be separately measured.','Minimum-30-group gate coarsens query-specific cells, without making cross-predicate calibration reliable.','Intervals are conditional on fitted profile; do not cover profile uncertainty.','Q063 SELECT only 17 entities; no formal task-level noninferiority claim.']}
    lab.dump(root/'operator22-cheap-D-report.json',result)
    print(json.dumps({'cheap_D_complete':True,'threshold':threshold,'regimes':[{k:r[k] for k in ['nominal_9B_fraction','actual_9B_calls','FP','FN']} for r in regimes]}))


if __name__=='__main__':main()
