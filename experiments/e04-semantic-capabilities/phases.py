"""Prepare independently auditable local, cost, and materialization probes."""
import argparse
import asyncio
import json
import os
import random
import re
from pathlib import Path

from api import credentials, digest, execute, freeze, sha
from decision import binary_questions

ROOT = Path(__file__).resolve().parents[2]


def subset(tasks, config):
    selected = []
    for qid in config['development_queries'] + config['verification_queries']:
        ts = [t for t in tasks if t['query_id'] == qid]
        selected.extend(random.Random(config['seed'] + qid).sample(ts, config['llm_thinking_subset_per_query']))
    return selected


def read_summaries(root):
    directory = root / 'summary'
    plan = {r['request_id']: r for r in json.loads((directory / 'plan.json').read_text())}
    latest = {r['request_id']: r for r in map(json.loads, (directory / 'responses.jsonl').read_text().splitlines()) if 'error_type' not in r}
    summaries = {}
    for key, response in latest.items():
        text = response['response']['choices'][0]['message'].get('content') or ''
        match = re.search(r'\{.*\}', text, re.S)
        if match:
            try:
                value = json.loads(match.group())['summary']
            except (ValueError, KeyError):
                continue
            if isinstance(value, str) and value.strip():
                summaries[plan[key]['metadata']['view_id']] = value.strip()
    return summaries


def prepare(root, mode):
    config = json.loads((root / 'manifest.json').read_text())['config']
    tasks = json.loads((root / 'tasks.json').read_text())
    views = json.loads((root / 'views.json').read_text())
    model = os.environ.get('GEMINI_DECISION_MODEL', 'gemini-decision-1')
    decision_endpoint = os.environ.get('GEMINI_DECISION_ENDPOINT', 'https://generativelanguage.googleapis.com/v1beta/decisions')
    llm_endpoint = config['llm_endpoint'] + '/v1/chat/completions'
    plan = []
    if mode in ['llm-short', 'llm-thinking']:
        selected = tasks if mode == 'llm-short' else subset(tasks, config)
        for task in selected:
            payload = {'model': 'qwen3.8-27b', 'messages': task['llm_messages'], 'temperature': 0.,
                       'max_tokens': config['llm_short_max_tokens'] if mode == 'llm-short' else config['llm_thinking_max_tokens'],
                       'chat_template_kwargs': {'enable_thinking': mode == 'llm-thinking'}}
            plan.append({'kind': 'llm', 'endpoint': llm_endpoint, 'metadata': {'task_id': task['task_id'], 'query_id': task['query_id'], 'mode': mode}, 'payload': payload})
    elif mode == 'summary':
        for view in views:
            payload = {'model': 'qwen3.8-27b', 'temperature': 0., 'max_tokens': config['summary_max_tokens'],
                       'chat_template_kwargs': {'enable_thinking': False},
                       'messages': [{'role': 'system', 'content': 'Create a compact factual digest of the supplied product fields, at most 80 English words. Preserve explicit product role, materials, supported uses, intended users, compatibility and important specifics. Do not infer unsupported facts or introduce facts from outside these fields. Do not decide any query. Output only a JSON object with one string field named summary.'},
                                    {'role': 'user', 'content': view['text']}]}
            plan.append({'kind': 'llm', 'endpoint': llm_endpoint,
                         'metadata': {'view_id': view['view_id'], 'doc_id': view['doc_id'], 'fields': view['fields'], 'mode': mode}, 'payload': payload})
    elif mode == 'decision-cost':
        for task in subset(tasks, config):
            questions = binary_questions(task)
            for name in ['noul_aligned', 'binary_choice_forward']:
                plan.append({'kind': 'decision', 'endpoint': decision_endpoint,
                             'metadata': {'task_id': task['task_id'], 'query_id': task['query_id'], 'mode': name},
                             'payload': {'model': model, 'input': task['content'], 'questions': {name: questions[name]}}})
    elif mode == 'decision-materialized':
        summaries = read_summaries(root)
        if set(summaries) != {v['view_id'] for v in views}:
            raise ValueError('Missing or invalid summaries; no silent raw fallback')
        view_map = {v['view_id']: v for v in views}
        for task in tasks:
            if task['op'] != 'join':
                continue
            blocks = ['[Condition]\n' + task['condition']]
            for side in ['left', 'right']:
                key = task[side + '_view_id']
                blocks.append(f'[{side.title()} Record: factual digest]\n{summaries[key]}\nOriginal field-view length in characters: {len(view_map[key]["text"])}')
            content = '\n\n'.join(blocks)
            questions = binary_questions(task)
            plan.append({'kind': 'decision', 'endpoint': decision_endpoint,
                         'metadata': {'task_id': task['task_id'], 'query_id': task['query_id'], 'mode': mode,
                                      'left_view_id': task['left_view_id'], 'right_view_id': task['right_view_id']},
                         'payload': {'model': model, 'input': content, 'questions': {'noul_aligned': questions['noul_aligned']}}})
    elif mode == 'embedding':
        items = {}
        for task in tasks:
            right = task['right_text'] if task['op'] == 'join' else task['left_text']
            query = task['condition'] + ('\n[Left Record]\n' + task['left_text'] if task['op'] == 'join' else '')
            query = 'Instruct: Retrieve records that satisfy the stated semantic condition, preserving Left and Right roles.\nQuery: ' + query
            for text in [query, right, task['left_text']]:
                items[digest(text)] = text
        entries = list(items.items())
        for i in range(0, len(entries), 32):
            chunk = entries[i:i + 32]
            plan.append({'kind': 'embedding', 'endpoint': config['embedding_endpoint'],
                         'metadata': {'mode': mode, 'text_ids': [k for k, _ in chunk]},
                         'payload': {'model': config['embedding_model'], 'input': [v for _, v in chunk], 'encoding_format': 'float'}})
    random.Random(config['seed']).shuffle(plan)
    freeze(root / mode, plan, {'config': config, 'tasks_sha256': sha(root / 'tasks.json'),
                              'views_sha256': sha(root / 'views.json'), 'mode': mode,
                              'quality_scope': 'Qwen protocol alignment; summaries are approximate transformations, not sufficient statistics'})
    print(json.dumps({'mode': mode, 'planned_http': len(plan)}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['prepare', 'run'])
    p.add_argument('root', type=Path)
    p.add_argument('mode', choices=['llm-short', 'llm-thinking', 'summary', 'embedding', 'decision-cost', 'decision-materialized'])
    p.add_argument('--retry-failed', action='store_true')
    a = p.parse_args()
    credentials(ROOT)
    if a.action == 'prepare':
        prepare(a.root, a.mode)
    else:
        concurrency = 8 if a.mode in ['llm-short', 'llm-thinking', 'summary'] else (1 if a.mode == 'embedding' else 4)
        asyncio.run(execute(a.root / a.mode, concurrency, a.retry_failed, 180 if a.mode.startswith('llm') else 90))


if __name__ == '__main__':
    main()
