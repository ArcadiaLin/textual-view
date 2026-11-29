"""Compare semantic capabilities without equating confidence scales or dollars."""
import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

from api import digest, sha
from metrics import apply_platt, fit_platt, logit, ranking_disagreements, summary, hard_summary


def read_run(root, name):
    folder = root / name
    if not (folder / 'responses.jsonl').exists():
        return {}, {}, []
    plan = {r['request_id']: r for r in json.loads((folder / 'plan.json').read_text())}
    all_rows = [json.loads(s) for s in (folder / 'responses.jsonl').read_text().splitlines()]
    good = {r['request_id']: r for r in all_rows if 'error_type' not in r}
    return plan, good, all_rows


def parse_verdict(row):
    choices = row['response'].get('choices', [])
    if not choices:
        return None
    content = choices[0]['message'].get('content') or ''
    matches = re.findall(r'<answer>\s*(TRUE|FALSE)\s*</answer>', content, re.I)
    return int(matches[-1].upper() == 'TRUE') if matches else None


def usage(row):
    u = row.get('response', {}).get('usage', {})
    return {'input': u.get('total_input_tokens', u.get('prompt_tokens')),
            'output': u.get('total_output_tokens', u.get('completion_tokens')),
            'cached': (u.get('prompt_tokens_details') or {}).get('cached_tokens')}


def analyze(root):
    tasks = json.loads((root / 'tasks.json').read_text())
    task_map = {t['task_id']: t for t in tasks}
    models = collections.defaultdict(dict)
    raw_probability = set()
    base_plan, base, _ = read_run(root, 'decision-base')
    for row in base.values():
        key = row['metadata']['task_id']
        parsed = row['parsed']
        for name in ['noul_generic', 'noul_aligned']:
            models[name][key] = parsed[name]
            raw_probability.add(name)
        f, r = parsed['binary_choice_forward']['opt_00'], parsed['binary_choice_reverse']['opt_01']
        for name, p in [('choice_forward', f), ('choice_reverse', r), ('choice_position_average', (f+r)/2)]:
            models[name][key] = p
            raw_probability.add(name)
        models['ordinal_score'][key] = parsed['score_aligned']['normalized']
    binary_position = {'n': len(models['choice_forward']),
                       'mean_absolute_probability_change': float(np.mean([abs(v - models['choice_reverse'][k]) for k,v in models['choice_forward'].items()])) if models['choice_forward'] else None,
                       'hard_flips': sum((p >= .5) != (models['choice_reverse'][k] >= .5) for k,p in models['choice_forward'].items())}
    rerank_path = root / 'reranker/scores.jsonl'
    if rerank_path.exists():
        for row in map(json.loads, rerank_path.read_text().splitlines()):
            models['reranker_' + row['mode']][row['task_id']] = row['logit']
    _, embedding, _ = read_run(root, 'embedding')
    vectors = {}
    for row in embedding.values():
        ids = row['metadata']['text_ids']
        for item in row['response']['data']:
            v = np.asarray(item['embedding'], dtype=float)
            vectors[ids[item['index']]] = v / max(np.linalg.norm(v), 1e-12)
    for t in tasks:
        query = t['condition'] + ('\n[Left Record]\n' + t['left_text'] if t['op'] == 'join' else '')
        query = 'Instruct: Retrieve records that satisfy the stated semantic condition, preserving Left and Right roles.\nQuery: ' + query
        document = t['right_text'] if t['op'] == 'join' else t['left_text']
        if digest(query) in vectors and digest(document) in vectors:
            models['embedding_predicate_aware'][t['task_id']] = float(vectors[digest(query)] @ vectors[digest(document)])
        if t['op'] == 'join' and digest(t['left_text']) in vectors and digest(t['right_text']) in vectors:
            models['embedding_pair_similarity'][t['task_id']] = float(vectors[digest(t['left_text'])] @ vectors[digest(t['right_text'])])
    formats = {}
    for name in ['llm-short', 'llm-thinking']:
        _, good, all_rows = read_run(root, name)
        invalid = 0
        for row in good.values():
            value = parse_verdict(row)
            if value is None:
                invalid += 1
            else:
                models[name][row['metadata']['task_id']] = float(value)
        formats[name] = {'http_success': len(good), 'unparsed_outputs': invalid, 'attempts': len(all_rows)}
    _, materialized, _ = read_run(root, 'decision-materialized')
    for row in materialized.values():
        models['materialized_noul'][row['metadata']['task_id']] = row['parsed']['noul_aligned']
        raw_probability.add('materialized_noul')
    result_models = {}
    for name, values in models.items():
        dev = [t for t in tasks if t['task_id'] in values and t['split'] == 'development' and t['label_qwen'] is not None]
        verify = [t for t in tasks if t['task_id'] in values and t['split'] == 'verification' and t['label_qwen'] is not None]
        # Hard LLM labels are decisions, not probabilistic confidences.
        is_hard = name.startswith('llm-')
        decision_summary = hard_summary if is_hard else summary
        def x(t):
            value = values[t['task_id']]
            return float(logit(value)) if name in raw_probability else value
        weights = fit_platt([x(t) for t in dev], [t['label_qwen'] for t in dev]) if dev and not is_hard else None
        out = {'score_kind': 'hard decision' if is_hard else ('reported probability' if name in raw_probability else 'uncalibrated ranking/ordinal score'),
               'calibration': weights, 'calibration_tasks': len(dev), 'by_query': {}}
        for qid in sorted({t['query_id'] for t in tasks}):
            ts = [t for t in tasks if t['query_id'] == qid and t['task_id'] in values and t['label_qwen'] is not None]
            if not ts:
                continue
            y, raw = [t['label_qwen'] for t in ts], [values[t['task_id']] for t in ts]
            q = {'n': len(ts), 'positives': sum(y), 'auc': None,
                 'rank_vs_noul': ranking_disagreements({t['task_id']: values[t['task_id']] for t in ts}, models['noul_aligned'])}
            from metrics import auc
            q['auc'] = auc(raw, y)
            if name in raw_probability or is_hard:
                q['raw'] = decision_summary(raw, y)
            if weights:
                q['calibrated'] = summary(apply_platt([x(t) for t in ts], weights), y)
            deterministic = [t for t in ts if t['label_deterministic'] is not None]
            if deterministic:
                pp = [values[t['task_id']] for t in deterministic] if name in raw_probability or is_hard else apply_platt([x(t) for t in deterministic], weights)
                q['deterministic'] = decision_summary(pp, [t['label_deterministic'] for t in deterministic])
            out['by_query'][str(qid)] = q
        if verify:
            y = [t['label_qwen'] for t in verify]
            if name in raw_probability or is_hard:
                out['verification_raw'] = decision_summary([values[t['task_id']] for t in verify], y)
            if weights:
                out['verification_calibrated'] = summary(apply_platt([x(t) for t in verify], weights), y)
        result_models[name] = out
    # Relative Choice: remap neutral sorted keys back to persistent record identities.
    _, choices, _ = read_run(root, 'decision-choice')
    choice_maps = {}
    for row in choices.values():
        m, probs = row['metadata'], row['parsed']['selection']
        mapped = {tid: probs[key] for key,tid in m['mapping'].items()}
        choice_maps[m['query_id'],m['block'],m['size'],m['allow_none'],m['permutation']] = (mapped, probs.get('opt_99'))
    position_checks, set_checks = [], []
    for key,(values,none) in choice_maps.items():
        qid,block,k,allow,perm = key
        if perm:
            original = choice_maps.get((qid,block,k,allow,0))
            if original:
                ref = original[0]
                position_checks.append({'query_id':qid,'size':k,'allow_none':allow,
                                        'max_probability_change':max(abs(values[t]-ref[t]) for t in values),
                                        'top_changed':max(values,key=values.get)!=max(ref,key=ref.get),
                                        **ranking_disagreements(values,ref)})
        elif k == 4:
            larger = choice_maps.get((qid,block,8,allow,0))
            if larger:
                other = larger[0]
                keys = sorted(values)
                odds = [abs(float(logit(values[a] / (values[a]+values[b])))-float(logit(other[a]/(other[a]+other[b]))))
                        for i,a in enumerate(keys) for b in keys[i+1:]]
                set_checks.append({'query_id':qid,'allow_none':allow,'max_pair_log_odds_change':max(odds),
                                   **ranking_disagreements(values,other)})
    cost = cost_analysis(root, tasks, base)
    result = {'scope':'exploratory Qwen-protocol alignment; not human-grounded correctness',
              'tasks':len(tasks),'labels':{str(q):{'n':sum(t['query_id']==q for t in tasks),'positives':sum(t['query_id']==q and t['label_qwen']==1 for t in tasks)} for q in sorted({t['query_id'] for t in tasks})},
              'binary_choice_position':binary_position,'models':result_models,'llm_formats':formats,
              'choice_position_checks':position_checks,'choice_candidate_set_checks':set_checks,
              'cost':cost,'analysis_source_sha256':sha(__file__)}
    (root/'analysis.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'binary_choice_position':binary_position,'models':{k:{'raw':v.get('verification_raw',{}).get('agreement'),'calibrated':v.get('verification_calibrated',{}).get('agreement')} for k,v in result_models.items()},'llm_formats':formats},indent=2))


def cost_analysis(root, tasks, base):
    _, singles, _ = read_run(root,'decision-cost')
    baseline = {r['metadata']['task_id']:r for r in base.values()}
    offsets = collections.defaultdict(list)
    by_task_cost = {}
    for row in singles.values():
        t,mode,q = row['metadata']['task_id'],row['metadata']['mode'],row['metadata']['query_id']
        if t in baseline:
            delta = usage(baseline[t])['input'] - usage(row)['input']
            offsets[q,mode].append(delta)
            by_task_cost[t,mode] = usage(row)['input']
    offset_summary = [{'query_id':q,'mode':m,'observations':len(v),'minimum':min(v),'maximum':max(v),'constant':len(set(v))==1} for (q,m),v in offsets.items()]
    inferred = {}
    for t,row in baseline.items():
        q = row['metadata']['query_id']
        vals = offsets.get((q,'noul_aligned'))
        if vals and len(set(vals)) == 1:
            inferred[t] = usage(row)['input'] - vals[0]
    _, materialized, _ = read_run(root,'decision-materialized')
    reuse = []
    for q in sorted({t['query_id'] for t in tasks if t['op']=='join'}):
        rows = [r for r in materialized.values() if r['metadata']['query_id']==q]
        raw = sum(inferred.get(r['metadata']['task_id'],0) for r in rows)
        compressed = sum(usage(r)['input'] or 0 for r in rows)
        reuse.append({'query_id':q,'compared_tasks':len(rows),'raw_single_noul_tokens_inferred':raw,
                      'digest_single_noul_tokens_observed':compressed,'token_saving':raw-compressed})
    _, summaries, _ = read_run(root,'summary')
    construction = {'input_tokens':sum(usage(r)['input'] or 0 for r in summaries.values()),
                    'output_tokens':sum(usage(r)['output'] or 0 for r in summaries.values()),'views':len(summaries)}
    ledger = []
    for name in ['decision-contract-smoke','decision-base','decision-choice','decision-cost','decision-materialized','embedding','llm-short','llm-thinking','summary']:
        _,good,all_rows = read_run(root,name)
        ledger.append({'run':name,'attempts':len(all_rows),'successes':len(good),'failures':sum('error_type' in r for r in all_rows),
                       'known_input_tokens':sum(usage(r)['input'] or 0 for r in all_rows),
                       'known_output_tokens':sum(usage(r)['output'] or 0 for r in all_rows),
                       'known_cached_tokens':sum(usage(r)['cached'] or 0 for r in all_rows) if any(usage(r)['cached'] is not None for r in all_rows) else None,
                       'usage_missing_attempts':sum(usage(r)['input'] is None for r in all_rows)})
    return {'single_primitive_offset_checks':offset_summary,'reuse':reuse,'construction_llm':construction,'ledger':ledger,
            'interpretation':'DM single-call costs outside the measured subset are inferred from tested additive offsets. Local LLM construction cost is not free and cannot be added to cloud dollars without a price scenario.'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    analyze(p.parse_args().root)
