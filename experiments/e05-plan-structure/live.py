"""New workload, shared data but private predicate instructions; reuse E04 ledger."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/e04-semantic-capabilities'))
from api import credentials, execute, freeze, sha


def question(t):
    return {'type': 'noul', 'instructions': t['rules'] + '\n[Condition]\n' + t['condition'] +
            '\nDetermine whether all required constraints are established by the supplied fields.',
            'criteria': {'true_description': 'All required constraints are satisfied under the stated evidence rules.',
                         'false_description': 'The condition is false or its required constraints are not established.'}}


def item(pair, mode, questions, data):
    return {'kind': 'decision',
            'endpoint': os.environ.get('GEMINI_DECISION_ENDPOINT', 'https://generativelanguage.googleapis.com/v1beta/decisions'),
            'metadata': {'pair': pair, 'mode': mode},
            'payload': {'model': os.environ.get('GEMINI_DECISION_MODEL', 'gemini-decision-1'),
                        'input': data, 'questions': questions}}


def prepare(out, source):
    tasks = json.loads(source.read_text())
    grouped = {q: {(t['left_doc_id'], t['right_doc_id']): t for t in tasks if t['query_id'] == q} for q in (63, 64)}
    plan, pairs = [], []
    for pair, a in grouped[63].items():
        b = grouped[64][pair]
        da = a['content'].split('\n\n[Left Record', 1)[1]
        db = b['content'].split('\n\n[Left Record', 1)[1]
        assert da == db and a['rules'] == b['rules']
        data = '[Left Record' + da
        qs = {'p63': question(a), 'p64': question(b)}
        for q in (63, 64):
            plan.append(item(pair, f'single_{q}', {f'p{q}': qs[f'p{q}']}, data))
        plan.append(item(pair, 'joint_heads', qs, data))
        combined = dict(a, condition='(' + a['condition'] + ') AND (' + b['condition'] + ')')
        plan.append(item(pair, 'direct_and', {'both': question(combined)}, data))
        pairs.append({'pair': pair, 'reference': [a['label_qwen'], b['label_qwen']]})
    random.Random(20261129).shuffle(plan)
    freeze(out, plan, {'stage': 'base', 'source': str(source.relative_to(ROOT)), 'source_sha256': sha(source),
                       'live_source_sha256': sha(__file__), 'seed': 20261129,
                       'pairs': pairs, 'quality': 'Qwen protocol agreement; exploratory; only two reference-positive AND pairs'})


def prepare_branches(out, base):
    plans = json.loads((base / 'plan.json').read_text())
    responses = [json.loads(s) for s in (base / 'responses.jsonl').read_text().splitlines()]
    by = {r['request_id']: r for r in responses if 'error_type' not in r}
    assert len(by) == len(plans), 'Complete base pass first; do not drop failures'
    singles = {(tuple(p['metadata']['pair']), p['metadata']['mode']): p for p in plans if p['metadata']['mode'].startswith('single_')}
    plan = []
    for p in plans:
        if not p['metadata']['mode'].startswith('single_'):
            continue
        q = int(p['metadata']['mode'].split('_')[1])
        if by[p['request_id']]['parsed'][f'p{q}'] < .5:
            continue
        other = 64 if q == 63 else 63
        original = singles[(tuple(p['metadata']['pair']), f'single_{other}')]
        row = item(p['metadata']['pair'], f'after_{q}', original['payload']['questions'], original['payload']['input'])
        row['metadata']['gate_request_id'] = p['request_id']
        plan.append(row)
    random.Random(20261129).shuffle(plan)
    freeze(out, plan, {'stage': 'branches', 'base_responses_sha256': sha(base / 'responses.jsonl'),
                       'live_source_sha256': sha(__file__), 'gate': 'fresh singleton probability >= 0.5'})


def analyze(out):
    base = out / 'base'
    manifest = json.loads((base / 'manifest.json').read_text())
    refs = {tuple(p['pair']): p['reference'] for p in manifest['metadata']['pairs']}
    rows = {}
    audit = {}
    for directory in [base, out / 'branches']:
        rs = [json.loads(s) for s in (directory / 'responses.jsonl').read_text().splitlines()]
        audit[directory.name] = {'attempts': len(rs), 'errors': sum('error_type' in r for r in rs)}
        for r in rs:
            if 'error_type' not in r:
                rows[(tuple(r['metadata']['pair']), r['metadata']['mode'])] = r
    def cost(r):
        return r['response']['usage']['total_input_tokens']
    result = {'audit': audit, 'n': len(refs), 'reference_positive': sum(all(y) for y in refs.values()),
              'plans': {}, 'head_drift': {}, 'frechet': {}}
    for mode in ['single_all', 'joint_heads', 'direct_and', '63_then_64', '64_then_63']:
        pred, tokens, calls = [], 0, 0
        for pair, ref in refs.items():
            a, b = rows[(pair, 'single_63')], rows[(pair, 'single_64')]
            if mode == 'single_all':
                ps = [a['parsed']['p63'], b['parsed']['p64']]
                used = [a, b]
            elif mode in ['joint_heads', 'direct_and']:
                r = rows[(pair, mode)]
                ps = list(r['parsed'].values())
                used = [r]
            else:
                q = int(mode[:2]); first = a if q == 63 else b
                used = [first]; ps = list(first['parsed'].values())
                if ps[0] >= .5:
                    second = rows[(pair, f'after_{q}')]
                    ps += list(second['parsed'].values()); used.append(second)
            pred.append((all(p >= .5 for p in ps), all(ref)))
            tokens += sum(cost(r) for r in used); calls += len(used)
        result['plans'][mode] = {'input_tokens': tokens, 'logical_calls': calls,
                                'correct': sum(p == y for p, y in pred), 'false_positive': sum(p and not y for p, y in pred),
                                'false_negative': sum(not p and y for p, y in pred)}
    for q in [63, 64]:
        differences = [abs(rows[(pair, 'single_' + str(q))]['parsed'][f'p{q}'] - rows[(pair, 'joint_heads')]['parsed'][f'p{q}']) for pair in refs]
        flips = sum((rows[(pair, 'single_' + str(q))]['parsed'][f'p{q}'] >= .5) !=
                    (rows[(pair, 'joint_heads')]['parsed'][f'p{q}'] >= .5) for pair in refs)
        result['head_drift'][str(q)] = {'mean_abs_probability': sum(differences)/len(differences), 'hard_flips': flips}
    violations = []
    for pair in refs:
        r = rows[(pair, 'joint_heads')]['parsed']; a, b = r['p63'], r['p64']
        both = rows[(pair, 'direct_and')]['parsed']['both']
        lo, hi = max(0, a+b-1), min(a,b)
        if both < lo-1e-6 or both > hi+1e-6:
            violations.append({'pair': pair, 'marginals': [a,b], 'and': both, 'bounds': [lo,hi]})
    result['frechet'] = {'violations': violations, 'interpretation': 'Scores from separate questions need not form coherent calibrated marginals.'}
    (out / 'analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({**result, 'frechet': {'violation_count': len(violations)}}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['prepare', 'branches', 'run', 'analyze'])
    p.add_argument('output', type=Path)
    p.add_argument('--retry-failed', action='store_true')
    a = p.parse_args(); credentials(ROOT)
    if a.action == 'prepare':
        prepare(a.output, ROOT / 'runs/semantic-capabilities/v1/tasks.json')
    elif a.action == 'branches':
        prepare_branches(a.output / 'branches', a.output / 'base')
    elif a.action == 'run':
        asyncio.run(execute(a.output, concurrency=4, retry_failed=a.retry_failed))
    else:
        analyze(a.output)
