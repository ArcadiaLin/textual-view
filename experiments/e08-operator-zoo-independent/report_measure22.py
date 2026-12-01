"""D evaluator for actual paired timing and predictions, never a runtime policy."""
import json
import os
from pathlib import Path
import shutil
import statistics

import numpy as np
from scipy.stats import t

import lab
from uncertainty import paired_intervals
from metrics22 import complete_metrics


def export_file(source,target):
    if Path(target).exists():
        if lab.sha(source)!=lab.sha(target):raise RuntimeError('existing artifact export differs')
        return str(target)
    try:os.link(source,target)
    except OSError:shutil.copyfile(source,target)
    return str(target)


def main():
    if not lab.ISOLATED:
        source=lab.RUN/'development/measurement/per-query-paired-v1'
        if not (source/'complete.json').exists():raise RuntimeError('actual measurement not complete')
        target=lab.RUN/'development/outputs/measurement'
        shutil.copytree(source,target,copy_function=export_file,dirs_exist_ok=True)
        if lab.sha(source/'complete.json')!=lab.sha(target/'complete.json'):raise RuntimeError('measurement export mismatch')
        return lab.sandbox([],script='report_measure22.py')
    root=Path('/work/measurement')
    if not (root/'complete.json').exists():raise RuntimeError('measurement incomplete; no partial success claim')
    rows=[];gold={}
    for qid in lab.CFG['operator22']['development_queries']:
        rows.extend(lab.jsonl(f'/inputs/Q{qid:03d}-select.jsonl'))
        gold.update({r['id']:r['label'] for r in lab.jsonl(f'/inputs/Q{qid:03d}-select.labels.jsonl')})
    baseline={};trials=[]
    for p in sorted(root.glob('repeat-*/timing.json')):
        timing=json.loads(p.read_text())
        pred={r['id']:r['prediction'] for r in lab.jsonl(p.parent/'predictions.jsonl')}
        if set(pred)!=set(gold) or any(v is None for v in pred.values()):raise RuntimeError('incomplete identity coverage; no quality conclusion')
        timing['predictions']=pred
        if timing['case']=='baseline':baseline[timing['repeat']]=timing
        else:trials.append(timing)
    if len(baseline)!=3:raise RuntimeError('three actual baseline executions required')
    configurations=[]
    for fraction in [0,.25,.5,1]:
        case=sorted([x for x in trials if x['case']==fraction],key=lambda x:x['repeat'])
        if len(case)!=3:raise RuntimeError('three actual strategy executions required')
        deltas=[x['end_to_end_wall_seconds']-baseline[x['repeat']]['end_to_end_wall_seconds'] for x in case]
        mean=statistics.mean(deltas)
        se=statistics.stdev(deltas)/np.sqrt(3)
        ci=[]
        for trial in case:
            reference=baseline[trial['repeat']]['predictions']
            outputs=trial['predictions']
            point=paired_intervals([r['groups'] for r in rows],[gold[r['id']] for r in rows],[reference[r['id']] for r in rows],[outputs[r['id']] for r in rows])
            per_query={}
            for qid in lab.CFG['operator22']['development_queries']:
                q=[r for r in rows if r['qid']==qid]
                per_query[str(qid)]={'FP':sum(outputs[r['id']]==1 and gold[r['id']]==0 for r in q),'FN':sum(outputs[r['id']]==0 and gold[r['id']]==1 for r in q),'uncertainty':paired_intervals([r['groups'] for r in q],[gold[r['id']] for r in q],[reference[r['id']] for r in q],[outputs[r['id']] for r in q])}
            ci.append({'repeat':trial['repeat'],'FP':sum(outputs[r['id']]==1 and gold[r['id']]==0 for r in rows),'FN':sum(outputs[r['id']]==0 and gold[r['id']]==1 for r in rows),'uncertainty':point,'per_query':per_query})
            ci[-1]['baseline_metrics']=complete_metrics([gold[r['id']] for r in rows],[reference[r['id']] for r in rows])
            ci[-1]['candidate_metrics']=complete_metrics([gold[r['id']] for r in rows],[outputs[r['id']] for r in rows])
        mismatches=sum(case[j]['predictions'][r['id']]!=case[0]['predictions'][r['id']] for j in [1,2] for r in rows)
        configurations.append({'fraction':fraction,'actual_candidate_seconds':[x['end_to_end_wall_seconds'] for x in case],'actual_paired_baseline_seconds':[baseline[x['repeat']]['end_to_end_wall_seconds'] for x in case],'paired_delta_seconds':deltas,'mean_delta_seconds':mean,'delta_observed_range_seconds':[min(deltas),max(deltas)],'conditional_t95_interval_seconds':[mean-float(t.ppf(.975,2))*se,mean+float(t.ppf(.975,2))*se],'conditional_one_sided_family_t_upper_seconds':mean+float(t.ppf(1-.05/22,2))*se,'t_interval_assumption':'three approximately independent timing repeats; df=2, hardware/input conditional; not a distribution-free guarantee','quality_by_repeat':ci,'prediction_mismatches_against_repeat0':mismatches,'model_calls':[x['calls'] for x in case]})
    result={'stage':'actual D paired executions, not frozen validation','configs':configurations,'common_9B_initialization':json.loads((root/'startup.json').read_text()),'limits':['CPU classifier training, labels, CAL statistics, and policy construction are separately charged investment.','BGE import/load/hash/scoring is inside every candidate trial; this is cold BGE and warm shared 9B, prefix cache off.','CPU/policy files and inputs cached by the OS across repeats; not a cold disk benchmark.','Quality intervals conditional on trained policy; do not include CAL profile uncertainty.','Q063 has only 17 SELECT entities; do not infer task-level noninferiority.']}
    lab.dump('/work/operator22-actual-D-timing.json',result)
    print(json.dumps({'actual_D_timing_report':True,'cases':[{k:c[k] for k in ['fraction','mean_delta_seconds','delta_observed_range_seconds','model_calls']} for c in configurations]}))


if __name__=='__main__':main()
