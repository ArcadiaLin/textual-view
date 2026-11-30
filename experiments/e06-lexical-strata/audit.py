"""Final input/source/request reconciliation; report quality failures honestly."""
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil

import numpy as np

from prepare import ROOT,sha
from semstats_adapter import make_plan,estimate


def run(root):
    root=root.resolve();manifest=json.loads((root/'manifest.json').read_text());checks={}
    for name,h in manifest['input_hashes'].items():assert sha(ROOT/name)==h,name
    metas=json.loads((root/'queries.json').read_text());n=test_n=0
    for m in metas:
        a=dict(np.load(root/f"Q{m['qid']:03d}"/'features.npz'));assert len(a['y'])==m['n'];assert np.isfinite(a['X']).all()
        assert len(set(a['ids']))==len(a['ids'])
        groups={s:set(a['groups'][a['split']==s])for s in ['train','validation','test']}
        assert not groups['train']&groups['test']and not groups['validation']&groups['test']and not groups['train']&groups['validation']
        n+=len(a['y']);test_n+=int((a['split']=='test').sum())
    assert n==226365 and len(metas)==49
    versions={sha(p):str(p.relative_to(ROOT))for p in list(Path(__file__).parent.glob('*.py'))+list(root.rglob('source/*.py'))+list(root.rglob('report-before*/report.py'))}
    phases=[]
    for path in root.rglob('manifest.json'):
        data=json.loads(path.read_text())
        for name,h in data.get('source_hashes',{}).items():assert h in versions,(path,name)
        phases.append({'path':str(path.relative_to(ROOT)),'sha256':sha(path)})
    plan=json.loads((root/'embedding/plan.json').read_text());tokens=encoded=0
    for i,p in enumerate(plan):
        directory=root/'embedding';payload={'model':'qwen3-embedding-8b','input':p['input'],'encoding_format':'float'}
        intent=json.loads((directory/f'intent-{i:04d}.json').read_text());request=json.loads((directory/f'request-{i:04d}.json').read_text())
        digest=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest();assert digest==intent['request_hash']
        raw=gzip.decompress((directory/f'response-{i:04d}.json.gz').read_bytes());assert hashlib.sha256(raw).hexdigest()==request['response_sha256']
        body=json.loads(raw);assert len(body['data'])==len(p['input']);encoded+=len(p['input']);tokens+=body['usage']['prompt_tokens']
    assert encoded==11392
    # Exercise actual upstream extrapolation, not a copied implementation alone.
    upstream=ROOT/'references/repos/SemanticCardinalityEstimation/src/sample.py'
    spec=importlib.util.spec_from_file_location('upstream_semstats_sample',upstream);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    m=metas[0];a=dict(np.load(root/f"Q{m['qid']:03d}"/'features.npz'));score=a['X'][:,m['features'].index('anchor_bm25_k1.2')]
    groups,candidates=make_plan(score,64);contribs=[[int(a['y'][i])for i in g['rows']]for g in groups]
    assert np.isclose(module.extrapolate(groups,contribs),estimate(groups,a['y']))and len(candidates)==len(a['y'])
    target_failures={}
    for phase in ['progressive','partition-compare','routing-reuse']:
        rows=json.loads((root/phase/'analysis.json').read_text());bad=[]
        for r in rows:
            precision=r.get('precision',r.get('actual_precision'));recall=r.get('recall',r.get('actual_recall'))
            if (precision is not None and precision<.95-1e-9)or(recall is not None and recall<.95-1e-9):
                bad.append({k:v for k,v in r.items()if k in ['qid','method','budget','partition','strategy','precision','recall','actual_precision','actual_recall','false_positive','missed_positive']})
            if phase!='routing-reuse':assert r['oracle_unique']+r['saved']==r['n']and r['known_facts_preserved']
        target_failures[phase]={'settings':len(rows),'observed_target_failures':bad,
            'interpretation':'Per-configuration probability target; repeated settings share samples and are not IID. Failures are not removed.'}
    broken=[]
    for path in list(Path(__file__).parent.glob('*.md'))+[ROOT/'docs/discussions/semantic-join-physical-optimization-design.md']:
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            target=target.split('#')[0]
            resolved=(path.parent/target).resolve()
            if resolved==root/'audit.json':continue  # This tool writes the referenced artifact below.
            if target and not target.startswith(('http:','https:'))and not resolved.exists():broken.append((path.name,target))
    assert not broken,broken
    final=root/'source-final';final.mkdir(exist_ok=True)
    for path in Path(__file__).parent.iterdir():
        if path.is_file()and path.suffix in ['.py','.md','.toml','.lock']:shutil.copyfile(path,final/path.name)
    checks={'queries':len(metas),'label_rows':n,'test_rows':test_n,'input_hashes_verified':True,'group_disjointness':True,
            'source_versions':len(versions),'phase_manifests':phases,'embedding_http_requests':len(plan),'embedding_input_tokens':tokens,
            'embedding_encoded_texts':encoded,'cloud_requests':0,'new_oracle_requests':0,
            'semstats_upstream_extrapolate_integration':True,'upstream_sample_sha256':sha(upstream),
            'nominal_quality_target_failures':target_failures,'markdown_links':'all exist',
            'source_hashes':{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},
            'limits':'Exploratory reused holdout, manual query engineering, fixed-model labels; no universal pruning or production saving guarantee.'}
    (root/'audit.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in checks.items()if k not in ['source_hashes','phase_manifests','nominal_quality_target_failures']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
