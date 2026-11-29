"""Bounded-concurrency HTTP ledger; secrets stay in headers, never artifacts."""
import asyncio
import datetime
import hashlib
import json
import os
import time
from pathlib import Path

import httpx


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def append(path, obj):
    with Path(path).open('a') as f:
        f.write(json.dumps(obj, ensure_ascii=False) + '\n')


def credentials(root):
    for line in (root / '.env').read_text().splitlines():
        key, sep, value = line.strip().removeprefix('export ').partition('=')
        if sep and key in {'X-goog-api-key', 'GEMINI_API_KEY', 'GEMINI_DECISION_ENDPOINT', 'GEMINI_DECISION_MODEL', 'GEMINI_PROXY'}:
            os.environ.setdefault(key, value.strip().strip('"').strip("'"))


def decision_parse(payload, body):
    result = {}
    for key, q in payload['questions'].items():
        answer = body['answers'][key]
        if q['type'] == 'noul':
            value = float(answer['noul'])
            if not 0 <= value <= 1:
                raise ValueError('Invalid noul probability')
            result[key] = value
        elif q['type'] == 'choice':
            probs = {k: float(v) for k, v in answer['probabilities'].items()}
            if set(probs) != set(q['criteria']) or any(not 0 <= v <= 1 for v in probs.values()) or abs(sum(probs.values()) - 1) > .001:
                raise ValueError('Invalid choice distribution')
            result[key] = probs
        elif q['type'] == 'score':
            score = float(answer['score'])
            if not 0 <= score <= len(q['criteria']) - 1:
                raise ValueError('Invalid ordinal score')
            result[key] = {'score': score, 'normalized': score / (len(q['criteria']) - 1), 'probabilities': answer.get('probabilities')}
        else:
            raise ValueError('Unsupported type')
    return result


def freeze(directory, plan, metadata):
    directory.mkdir(parents=True, exist_ok=False)
    for i, row in enumerate(plan):
        row['request_id'] = f'{i:06d}'
    manifest = {'time_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'plan_hash': digest(plan), 'metadata': metadata,
                'source_hashes': {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')}}
    (directory / 'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    (directory / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))


async def execute(directory, concurrency=4, retry_failed=False, timeout=90):
    plan = json.loads((directory / 'plan.json').read_text())
    manifest = json.loads((directory / 'manifest.json').read_text())
    assert digest(plan) == manifest['plan_hash'], 'Frozen request plan changed'
    for name, h in manifest['source_hashes'].items():
        assert sha(Path(__file__).parent / name) == h, f'Source changed since freeze: {name}'
    trace = directory / 'responses.jsonl'
    old = [json.loads(s) for s in trace.read_text().splitlines()] if trace.exists() else []
    succeeded = {r['request_id'] for r in old if 'error_type' not in r}
    attempted = {r['request_id'] for r in old}
    intents_path = directory / 'attempts.jsonl'
    intents = [json.loads(s) for s in intents_path.read_text().splitlines()] if intents_path.exists() else []
    if {r['request_id'] for r in intents} - attempted:
        raise RuntimeError('Interrupted request intent requires reconciliation; refusing to resend')
    todo = [r for r in plan if r['request_id'] not in (succeeded if retry_failed else attempted)]
    proxy = os.environ.get('GEMINI_PROXY', 'http://127.0.0.1:10809')
    key = os.environ.get('X-goog-api-key') or os.environ.get('GEMINI_API_KEY')
    sem = asyncio.Semaphore(concurrency)
    started = time.perf_counter()
    count = 0
    async with httpx.AsyncClient(proxy=proxy or None, timeout=timeout, trust_env=False) as cloud, httpx.AsyncClient(timeout=timeout, trust_env=False) as local:
        async def one(item):
            nonlocal count
            async with sem:
                endpoint = item['endpoint']
                client = cloud if endpoint.startswith('https:') else local
                headers = {'X-goog-api-key': key} if endpoint.startswith('https:') else {}
                if endpoint.startswith('https:') and not key:
                    raise RuntimeError('Gemini credential missing')
                base = {'request_id': item['request_id'], 'metadata': item['metadata'],
                        'request_hash': digest(item['payload']), 'explicit_recovery': retry_failed}
                append(intents_path, {**base, 'time_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
                before = time.perf_counter()
                body = None
                try:
                    response = await client.post(endpoint, json=item['payload'], headers=headers)
                    response.raise_for_status()
                    body = response.json()
                    parsed = decision_parse(item['payload'], body) if item['kind'] == 'decision' else None
                    result = {**base, 'seconds': time.perf_counter() - before, 'response': body,
                              'parsed': parsed, 'http_attempts': 1}
                except Exception as e:
                    result = {**base, 'seconds': time.perf_counter() - before, 'error_type': type(e).__name__,
                              'http_status': getattr(getattr(e, 'response', None), 'status_code', None), 'http_attempts': 1}
                    if body is not None:
                        result['response'] = body
                append(trace, result)
                count += 1
                if count % 16 == 0 or 'error_type' in result:
                    print(json.dumps({'run': directory.name, 'completed_this_pass': count, 'todo': len(todo),
                                      'last_error': result.get('error_type'), 'seconds': round(time.perf_counter() - started, 1)}), flush=True)
        await asyncio.gather(*(one(item) for item in todo))
    append(directory / 'passes.jsonl', {'time_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                      'attempts': count, 'concurrency': concurrency, 'phase_seconds': time.perf_counter() - started,
                                      'retry_failed': retry_failed})

