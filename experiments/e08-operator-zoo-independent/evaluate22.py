"""Trusted held-out evaluator. Publish scores to users, not later D workers."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np

import lab
from metrics22 import complete_metrics
from uncertainty import paired_intervals


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--repository',type=Path,default=lab.REPO);args=parser.parse_args()
    repo=args.repository.resolve();root=repo/'runs/operator-zoo-independent/v1/validation/operator22-v1'
    freeze=json.loads((root/'freeze.json').read_text())
    execution=json.loads((root/'execution-complete.json').read_text())
    if execution['generation_attempts']>freeze['max_generation_attempts']:raise RuntimeError('validation budget exceeded')
    for relative,expected in freeze['file_hashes'].items():
        if lab.sha(root/relative)!=expected:raise RuntimeError('frozen input/code/policy/labels changed')
    # Check the original frozen label artifacts too, without modifying or using them in inference.
    for item in json.loads((repo/'runs/operator-zoo-independent/v1/preflight/input-verification.json').read_text()):
        if 'labels.parquet' in item['path'] and lab.sha(repo/item['path'])!=item['sha256']:raise RuntimeError('E2 gold changed')
    policy=json.loads((root/'policy/policy22.json').read_text())
    single=json.loads((root/'policy/policy22-single.json').read_text())
    tasks=[];dispatch_count=8
    for spec in freeze['tasks']:
        qid=spec['qid'];rows=list(lab.jsonl(root/spec['input_file']))
        gold={r['id']:r['label'] for r in lab.jsonl(root/spec['labels_file'])}
        if len(rows)!=spec['N'] or {r['id'] for r in rows}!=set(gold):raise RuntimeError('candidate-domain mismatch')
        arms={}
        for arm in freeze['arms']:
            directory=root/'outputs'/f'Q{qid:03d}'/arm
            predictions={r['id']:r for r in lab.jsonl(directory/'predictions.jsonl')}
            if set(predictions)!=set(gold):raise RuntimeError('output identity coverage mismatch')
            observations=list(lab.jsonl(directory/'attempts.jsonl'))
            dispatched=list(lab.jsonl(directory/'dispatches.jsonl'))
            dispatch_count+=len(dispatched)
            timing=json.loads((directory/'timing.json').read_text())
            if timing['calls']!=len(dispatched) or len(observations)!=len(dispatched):raise RuntimeError('attempt ledger incomplete')
            predicted=[predictions[r['id']]['prediction'] for r in rows]
            unresolved=sum(p is None for p in predicted)
            metrics=complete_metrics([gold[r['id']] for r in rows],predicted) if not unresolved else None
            known_errors=sum(p is not None and p!=gold[r['id']] for p,r in zip(predicted,rows))
            base={'metrics':metrics,'unresolved':unresolved,'loss_bounds_for_unresolved':[known_errors/len(rows),(known_errors+unresolved)/len(rows)],'calls':timing['calls'],'seconds':timing['actual_wall_seconds'],'timing':timing,'tokens':{k:sum(r.get('response',{}).get('usage',{}).get(k,0) for r in observations) for k in ['prompt_tokens','completion_tokens']}}
            if arm!='baseline':
                pfile=policy if arm=='joint-quarter' else single
                expected=[];probabilities=[]
                for r in rows:
                    d=predictions[r['id']]
                    cell=pfile['profile'].get(d.get('source'),pfile['profile']['global'])
                    probabilities.append(cell['P_positive'])
                    expected.append(cell['P_9B_error'] if d['route_9B'] else min(cell['P_positive'],1-cell['P_positive']))
                base.update(predicted_errors=float(sum(expected)),actual_known_errors=known_errors,gold_positive_probability_Brier=float(np.mean((np.asarray(probabilities)-np.asarray([gold[r['id']] for r in rows]))**2)),observed_routed_items=sum(d['route_9B'] for d in predictions.values()),nominal_routed_items=int(np.floor(.25*len(rows))),forecast_scope='CAL-only frequencies; no online gold; forced fallback may exceed nominal fraction')
            arms[arm]=base
        for arm in ['joint-quarter','single-quarter']:
            if arms[arm]['metrics'] is not None and arms['baseline']['metrics'] is not None:
                bp={r['id']:r['prediction'] for r in lab.jsonl(root/'outputs'/f'Q{qid:03d}'/'baseline/predictions.jsonl')}
                cp={r['id']:r['prediction'] for r in lab.jsonl(root/'outputs'/f'Q{qid:03d}'/arm/'predictions.jsonl')}
                arms[arm]['quality_uncertainty']=paired_intervals([r['groups'] for r in rows],[gold[r['id']] for r in rows],[bp[r['id']] for r in rows],[cp[r['id']] for r in rows])
                arms[arm]['cost_delta_point_seconds']=arms[arm]['seconds']-arms['baseline']['seconds']
                arms[arm]['cost_confidence_interval']=None
            else:arms[arm]['quality_uncertainty']=None
        tasks.append({'qid':qid,'role':spec['role'],'N':spec['N'],'groups':spec['groups'],'arms':arms})
    if dispatch_count!=execution['generation_attempts']:raise RuntimeError('global attempt count mismatch')
    state=json.loads((root/'server-state.json').read_text())
    ts=lambda value:datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()
    device_seconds=ts(state['state']['FinishedAt'])-ts(state['created'])
    report={'operator':22,'stage':'frozen V-record/V-query; first and only scoring pass for this implementation','freeze_sha256':lab.sha(root/'freeze.json'),'tasks':tasks,'selector':freeze['selector'],'generation_attempts':dispatch_count,'allocated_A800_device_seconds':device_seconds,'device_accounting':'9B container lifetime includes all sequential GPU3 BGE invocations; same-device intervals are not double counted','startup':json.loads((root/'startup.json').read_text()),'cost_uncertainty':'One full-domain matched execution; no V timing confidence interval. Three paired repeats of all arms exceed 20000 attempts. D timing intervals are not silently transferred.','historical_investment':'runs/operator-zoo-independent/v1/preflight/operator22-historical-label-investment.json','development_investment':'runs/operator-zoo-independent/v1/preflight/operator22-development-cost-inventory.json','admitted_regions_after_validation':[],'limitations':['Raw arms are diagnostics; no V outcome changes the pre-frozen baseline selector.','Quality intervals condition on the fitted CAL profile, excluding profile-estimation uncertainty.','No inference of perfect recall in zero-positive tasks.','Historical response latency is not allocated GPU time; complete monetary ROI is not established.','V outcomes are sealed from further D development until its methods freeze.']}
    lab.dump(root/'scored-report.json',report)
    def f(value):return '不可估计' if value is None else f'{value:.4f}'
    lines=['# E08 冻结验证记录（与后续D开发隔离）','', '本文件由隔离评估器生成。开发进程不读取这里的分数、标签或原始回答；先前设计假说和D观察保留在主实验记录。', '', '## 22：异构代理分歧路由', '', f"冻结配置：`{lab.sha(root/'freeze.json')}`。同模型Qwen3.5-9B、BF16、temperature=0、seed=20261130、逐项64 tokens、强制答案格式；所有字段、方向和候选身份沿用E2冻结输入。", '', 'D阶段没有准入的优势区域，预先冻结的部署选择器返回逐项9B。以下CPU+BGE→9B及单CPU→9B均为预先固定的25%回退诊断臂；不在V结果中挑赢家或改阈值。', '', '| 集合/任务 | N | 策略 | FP | FN | Precision | Recall | F1 | 请求数 | 实测秒 |', '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for task in tasks:
        for arm,data in task['arms'].items():
            m=data['metrics'] or {}
            lines.append(f"| {task['role']}/Q{task['qid']:03d} | {task['N']} | {arm} | {m.get('FP','未决')} | {m.get('FN','未决')} | {f(m.get('precision'))} | {f(m.get('recall'))} | {f(m.get('F1'))} | {data['calls']} | {data['seconds']:.3f} |")
    lines+=['', '### 条件预测与区间', '', '| 任务 | 诊断臂 | 预测/已观察错误 | 平衡损失差及条件95%区间 | 族水平单侧上界 | 成本点差（秒） |', '|---|---|---|---|---|---|']
    for task in tasks:
        for arm in ['joint-quarter','single-quarter']:
            data=task['arms'][arm];unc=data.get('quality_uncertainty')
            if unc:
                q=unc['intervals'][0]
                text=f"{q['point']:.5f} [{q['descriptive_95'][0]:.5f}, {q['descriptive_95'][1]:.5f}]";upper=f"{q['one_sided_family_upper']:.5f}"
            else:text=upper='未决，不能判定'
            lines.append(f"| Q{task['qid']:03d} | {arm} | {data['predicted_errors']:.2f}/{data['actual_known_errors']} | {text} | {upper} | {f(data.get('cost_delta_point_seconds'))} |")
    lines+=['', '区间按实体组保留共享记录相关性，条件于已拟合策略；它们不是包含画像估计误差的非劣性证书。1:5与5:1损失、分支支持量、未决最坏损失界、CPU/内存及token台账均见原始报告。', '', f"本次生成尝试{dispatch_count}次，单张A800分配{device_seconds:.3f}秒（含模型初始化、空闲、失败、BGE和输出）。同GPU共存模型只算设备区间并集。部署建设、统计、历史标签与D搜索投资另列，不能用执行点差直接宣称首次总成本回本。", '', '完整V数据与对照优先于重复计时；全域三次配对超出已冻结20000次调用上限，因此这里只有一次计时、没有V成本置信区间。D中的三次重复不冒充V重复。', '', '冻结选择器不因这些诊断结果改变，尚无按预设完整门槛准入的新区域。任何事后看似有利的点必须与执行前选择能力、单代理对照、FN代价以及支持量一起解释；后续方法不能据此修改提示或分区。', '', '复现：`uv run --project experiments/e08-operator-zoo-independent python experiments/e08-operator-zoo-independent/freeze22.py`，随后运行 `validate22.py`。采集入口拒绝重用已冻结/已启动目录；评估可用冻结副本 `evaluate22.py --repository /home/lzx/projs/textual-view` 重建，无新模型调用。', '', '产物：`runs/operator-zoo-independent/v1/validation/operator22-v1/`，包含不可变代码、策略/模型哈希、输入与标签哈希、每次dispatch/响应、CPU/内存、实际计时及 `scored-report.json`。原始V标签/回答不进入D开发挂载。', '']
    destination=repo/'docs/experiments/2026-12-01-operator-zoo-independent-validation.md'
    if destination.exists():
        previous=destination.read_text()
        if '## 22：' in previous:raise RuntimeError('validation chapter exists; do not overwrite reviewed results')
        with destination.open('a') as doc:doc.write('\n'.join(lines[4:]))
    else:destination.write_text('\n'.join(lines))
    lab.dump(root/'evaluation-complete.json',{'operator':22,'published_document':str(destination.relative_to(repo)),'report_sha256':lab.sha(root/'scored-report.json'),'label_free_runtime_verified':True,'all_planned_task_arms_verified':True,'timestamp':time.time()})
    status=json.loads((root/'public-status.json').read_text());status.update(phase='evaluated',all_planned_task_arms_verified=True,publication=str(destination.relative_to(repo)),V_scoring_feedback_exposed=False)
    lab.dump(root/'public-status.json',status)
    print(json.dumps({'operator':22,'evaluation_complete':True,'public_status_only':True,'scores_returned':False}))


if __name__=='__main__':main()
