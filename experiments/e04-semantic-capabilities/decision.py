"""Aligned binary substitutions and candidate-set dependence experiments."""
import argparse
import asyncio
import json
import os
import random
from pathlib import Path

from api import credentials, execute, freeze, sha

ROOT = Path(__file__).resolve().parents[2]


def binary_questions(task):
    generic = 'Determine whether [Condition] holds for the supplied record or ordered pair.'
    aligned = task['rules'] + '\nDetermine whether [Condition] holds. All required constraints must be supported by the supplied fields.'
    true = 'All constraints of [Condition] are satisfied under the stated evidence rules.'
    false = '[Condition] is false or its required constraints are not established under the stated evidence rules.'
    return {
        'noul_generic': {'type': 'noul', 'instructions': generic,
                         'criteria': {'true_description': 'The condition holds.', 'false_description': 'The condition does not hold.'}},
        'noul_aligned': {'type': 'noul', 'instructions': aligned,
                         'criteria': {'true_description': true, 'false_description': false}},
        'binary_choice_forward': {'type': 'choice', 'instructions': aligned,
                                  'criteria': {'opt_00': true, 'opt_01': false}},
        'binary_choice_reverse': {'type': 'choice', 'instructions': aligned,
                                  'criteria': {'opt_00': false, 'opt_01': true}},
        'score_aligned': {'type': 'score', 'instructions': aligned + '\nRate the strength of evidence that ALL required constraints hold.',
                          'criteria': ['The supplied fields contradict the condition.',
                                       'Required evidence is absent; the condition is not established.',
                                       'Some constraints are supported but at least one required constraint is not established.',
                                       'All required constraints have strong support.',
                                       'All required constraints have explicit and unambiguous support.']}}


def build_base(tasks, model, endpoint):
    return [{'kind': 'decision', 'endpoint': endpoint,
             'metadata': {'task_id': t['task_id'], 'query_id': t['query_id'], 'mode': 'binary_capabilities'},
             'payload': {'model': model, 'input': t['content'], 'questions': binary_questions(t)}} for t in tasks]


def build_choice(tasks, model, endpoint, config):
    plan = []
    rng = random.Random(config['seed'])
    for qid in config['choice_queries']:
        ts = [t for t in tasks if t['query_id'] == qid]
        # Four disjoint blocks, sizes nested within each block; labels not inspected.
        for block in range(4):
            candidates = ts[block * 8:(block + 1) * 8]
            for k in config['candidate_set_sizes']:
                group = candidates[:k]
                for permutation in range(config['choice_permutations']):
                    order = list(range(k))
                    if permutation:
                        rng.shuffle(order)
                    for allow_none in [False, True]:
                        mapping = {f'opt_{j:02d}': group[i]['task_id'] for j, i in enumerate(order)}
                        criteria = {key: next(t['left_text'] for t in group if t['task_id'] == tid) for key, tid in mapping.items()}
                        if allow_none:
                            criteria['opt_99'] = 'None of the candidates satisfies the condition under the stated evidence rules.'
                        instructions = group[0]['rules'] + '\nChoose the candidate that best satisfies [Condition]. This is a relative selection, not a list of all matching records.'
                        if allow_none:
                            instructions += ' Choose opt_99 when no candidate satisfies the condition.'
                        plan.append({'kind': 'decision', 'endpoint': endpoint,
                                     'metadata': {'query_id': qid, 'block': block, 'size': k, 'permutation': permutation,
                                                  'allow_none': allow_none, 'mapping': mapping, 'mode': 'candidate_choice'},
                                     'payload': {'model': model, 'input': '[Condition]\n' + group[0]['condition'],
                                                 'questions': {'selection': {'type': 'choice', 'instructions': instructions, 'criteria': criteria}}}})
    return plan


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['prepare', 'run'])
    p.add_argument('root', type=Path)
    p.add_argument('--mode', choices=['base', 'choice'], default='base')
    p.add_argument('--retry-failed', action='store_true')
    a = p.parse_args()
    credentials(ROOT)
    config = json.loads((a.root / 'manifest.json').read_text())['config']
    output = a.root / ('decision-' + a.mode)
    if a.action == 'prepare':
        tasks = json.loads((a.root / 'tasks.json').read_text())
        model = os.environ.get('GEMINI_DECISION_MODEL', 'gemini-decision-1')
        endpoint = os.environ.get('GEMINI_DECISION_ENDPOINT', 'https://generativelanguage.googleapis.com/v1beta/decisions')
        plan = build_base(tasks, model, endpoint) if a.mode == 'base' else build_choice(tasks, model, endpoint, config)
        random.Random(config['seed']).shuffle(plan)
        freeze(output, plan, {'tasks_sha256': sha(a.root / 'tasks.json'), 'config': config,
                              'scope': 'binary semantic substitution' if a.mode == 'base' else 'relative-choice ranking/set/position sensitivity'})
        print(json.dumps({'mode': a.mode, 'planned_http': len(plan)}))
    else:
        asyncio.run(execute(output, config['decision_concurrency'], a.retry_failed, config['timeout_seconds']))


if __name__ == '__main__':
    main()
