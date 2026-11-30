"""Reconcile frozen request plans, attempts, responses and local source provenance."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from live import ROOT, sha


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def audit(out):
    out=out.resolve()
    summary={'http':[],'offline':[],'sources':{},'local_links':[]}
    total_attempts=total_errors=total_tokens=0
    for path in sorted(out.rglob('plan.json')):
        directory=path.parent;plan=json.loads(path.read_text());manifest=json.loads((directory/'manifest.json').read_text())
        assert digest(plan)==manifest['plan_hash']
        assert len({p['request_id']for p in plan})==len(plan)
        by={p['request_id']:p for p in plan}
        attempts=list(map(json.loads,(directory/'attempts.jsonl').read_text().splitlines()))
        responses=list(map(json.loads,(directory/'responses.jsonl').read_text().splitlines()))
        assert Counter(r['request_id']for r in attempts)==Counter(r['request_id']for r in responses),'Unresolved intent'
        success={r['request_id']:r for r in responses if 'error_type'not in r}
        assert set(success)==set(by),'Missing successful result'
        for r in responses:
            assert r['request_hash']==digest(by[r['request_id']]['payload'])
        for name,h in manifest['source_hashes'].items():
            assert sha(ROOT/'experiments/e04-semantic-capabilities'/name)==h
        key='selection_source_sha256'if 'selection_source_sha256'in manifest['metadata']else 'live_source_sha256'
        filename='selection.py'if key.startswith('selection')else 'live.py'
        assert sha(Path(__file__).with_name(filename))==manifest['metadata'][key]
        tokens=sum(r.get('response',{}).get('usage',{}).get('total_input_tokens',0)for r in responses)
        errors=sum('error_type'in r for r in responses)
        summary['http'].append({'path':str(directory.relative_to(ROOT)),'requests':len(plan),
                                'attempts':len(attempts),'errors':errors,'known_input_tokens':tokens,
                                'response_sha256':sha(directory/'responses.jsonl')})
        total_attempts+=len(attempts);total_errors+=errors;total_tokens+=tokens
    versions={}
    for p in list(Path(__file__).parent.glob('*.py'))+list(out.rglob('source/*.py'))+list(out.rglob('sources/*.py')):
        versions.setdefault(sha(p),str(p.relative_to(ROOT)))
    for kind in ['offline','tradeoff','factors','factor-planning']:
        path=out/kind/('manifest.json'if kind=='offline'else'analysis.json')
        data=json.loads(path.read_text())
        for name,h in data['source_hashes'].items():
            assert h in versions, f'Missing source version: {kind}/{name}'
        summary['offline'].append({'path':str(path.relative_to(ROOT)),'sha256':sha(path),'source_versions_resolved':True})
    for p in Path(__file__).parent.glob('*.py'):
        summary['sources'][p.name]=sha(p)
    doc=ROOT/'docs/discussions/semantic-join-physical-optimization-design.md'
    broken=[]
    for match in re.finditer(r'\]\(([^)]+)\)',doc.read_text()):
        target=match.group(1).split('#')[0]
        if target and not target.startswith(('http:','https:')):
            if not (doc.parent/target).resolve().exists():
                broken.append(target)
    assert not broken,broken
    summary.update({'total_http_attempts':total_attempts,'http_errors':total_errors,
                    'known_dm_input_tokens':total_tokens,'paid_scenario_usd_at_0_10_per_million':total_tokens*.1/1e6,
                    'billing_note':'Scenario using previously recorded list price, not a fresh price verification or actual invoice; failed requests may have unknown billing.',
                    'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    'quality_scope':'exploratory; fixed labels are model protocol outputs; not calibrated reliability or end-to-end optimizer savings',
                    'local_links':'all targets in discussion document exist'})
    (out/'audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    sources=out/'source-final';sources.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob('*.py'):
        (sources/p.name).write_bytes(p.read_bytes())
    print(json.dumps({k:v for k,v in summary.items()if k not in ['http','offline','sources']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    audit(Path(sys.argv[1]))
