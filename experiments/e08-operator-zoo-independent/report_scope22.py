"""D-only evaluator for independent-query cold-BGE measurements."""
from pathlib import Path
import json
import shutil
import statistics

from scipy.stats import t

import lab
from report_measure22 import export_file
from uncertainty import paired_intervals
from metrics22 import complete_metrics


def main():
    if not lab.ISOLATED:
        source=lab.RUN/'development/scope/per-query-cold-v1'
        if not (source/'complete.json').exists():raise RuntimeError('standalone trials incomplete')
        shutil.copytree(source,lab.RUN/'development/outputs/scope',copy_function=export_file,dirs_exist_ok=True)
        return lab.sandbox([],script='report_scope22.py')
    root=Path('/work/scope');results=[]
    for qid in [28,44,63]:
        rows=list(lab.jsonl(f'/inputs/Q{qid:03d}-select.jsonl'))
        gold={r['id']:r['label'] for r in lab.jsonl(f'/inputs/Q{qid:03d}-select.labels.jsonl')}
        baselines=[];candidates=[];deltas=[];quality=[]
        for repeat in range(3):
            bdir=root/f'Q{qid:03d}-r{repeat}-baseline';cdir=root/f'Q{qid:03d}-r{repeat}-candidate'
            b=json.loads((bdir/'timing.json').read_text());c=json.loads((cdir/'timing.json').read_text())
            bp={r['id']:r['prediction'] for r in lab.jsonl(bdir/'predictions.jsonl')};cp={r['id']:r['prediction'] for r in lab.jsonl(cdir/'predictions.jsonl')}
            if set(bp)!=set(gold) or set(cp)!=set(gold) or None in bp.values() or None in cp.values():raise RuntimeError('unresolved/coverage failure')
            baselines.append(b['actual_wall_seconds']);candidates.append(c['actual_wall_seconds']);deltas.append(c['actual_wall_seconds']-b['actual_wall_seconds'])
            quality.append({'repeat':repeat,'baseline_FP':sum(bp[k]==1 and gold[k]==0 for k in gold),'baseline_FN':sum(bp[k]==0 and gold[k]==1 for k in gold),'candidate_FP':sum(cp[k]==1 and gold[k]==0 for k in gold),'candidate_FN':sum(cp[k]==0 and gold[k]==1 for k in gold),'uncertainty':paired_intervals([r['groups'] for r in rows],[gold[r['id']] for r in rows],[bp[r['id']] for r in rows],[cp[r['id']] for r in rows])})
            quality[-1]['baseline_metrics']=complete_metrics([gold[k] for k in gold],[bp[k] for k in gold])
            quality[-1]['candidate_metrics']=complete_metrics([gold[k] for k in gold],[cp[k] for k in gold])
        mean=statistics.mean(deltas);se=statistics.stdev(deltas)/(3**.5)
        results.append({'qid':qid,'N':len(rows),'baseline_seconds':baselines,'candidate_seconds':candidates,'mean_cost_delta_seconds':mean,'observed_delta_range_seconds':[min(deltas),max(deltas)],'conditional_t95_interval_seconds':[mean-float(t.ppf(.975,2))*se,mean+float(t.ppf(.975,2))*se],'quality':quality})
    report={'stage':'actual D-select experiments, not frozen validation','scope':'one query per invocation; warm 9B and cold BGE; same quarter-fallback policy as pooled timing','tasks':results,'startup':json.loads((root/'startup.json').read_text()),'complete':json.loads((root/'complete.json').read_text()),'limits':['Three repeated timing trials only; t intervals assume approximate independent noise.','Q063 only 17 entities: no formal task-level noninferiority guarantee.','One cold BGE load per query, versus one shared load for three queries in the earlier workload.','Other label, calibration and policy construction costs still charged separately.']}
    lab.dump('/work/operator22-standalone-D-report.json',report)
    print(json.dumps({'standalone_D_report':True,'costs':[{k:r[k] for k in ['qid','N','mean_cost_delta_seconds','conditional_t95_interval_seconds']} for r in results]}))


if __name__=='__main__':main()
