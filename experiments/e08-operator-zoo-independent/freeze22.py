"""Seal operator22 before V execution; only the custodian holds V labels."""
from pathlib import Path
import json
import shutil
import time

import lab


def main():
    root=lab.RUN/'validation/operator22-v1'
    if root.exists():raise RuntimeError('freeze already exists: inspect it, do not overwrite')
    inventory=json.loads((lab.RUN/'preflight/operator22-development-cost-inventory.json').read_text())
    assert inventory['development_inference_stopped'] and inventory['conservative_generation_upper_bound']<=12000
    for item in json.loads((lab.RUN/'preflight/input-verification.json').read_text()):
        if lab.sha(lab.REPO/item['path'])!=item['sha256']:raise RuntimeError('frozen E2 input changed')
    model_files=json.loads((lab.RUN/'preflight/model-files.json').read_text())
    for item in model_files:
        if lab.sha(Path('/srv/models/Qwen3.5-9B')/item['Path'])!=item['actual_sha256']:raise RuntimeError('9B checkpoint changed')
    root.mkdir(parents=True)
    code=root/'code';code.mkdir();(code/'.venv').mkdir()
    for p in lab.EXP.iterdir():
        if p.suffix in ['.py','.json','.toml','.lock']:shutil.copyfile(p,code/p.name)
    policy=root/'policy';policy.mkdir()
    for name in ['policy22.json','policy22-single.json','lexical-C10.joblib']:
        shutil.copyfile(lab.RUN/'development/outputs'/name,policy/name)
    labels=root/'labels';labels.mkdir()
    public=root/'public';public.mkdir()
    splits=json.loads((lab.RUN/'preflight/splits.json').read_text())
    tasks=[]
    for qid in [28,44,63,45,34,98]:
        entry=next(x for x in splits if x['qid']==qid and x['role']=='validation')
        source=lab.RUN/entry['input'];y=source.with_name(source.name.replace('.jsonl','.labels.jsonl'))
        if lab.sha(source)!=entry['input_sha256'] or lab.sha(y)!=entry['labels_sha256']:raise RuntimeError('split changed')
        directory=public/f'Q{qid:03d}';directory.mkdir()
        shutil.copyfile(source,directory/source.name);shutil.copyfile(y,labels/y.name)
        tasks.append({'qid':qid,'role':'V-record' if qid in [28,44,63] else 'V-query','N':entry['rows'],'groups':entry['unique_groups'],'input_file':f'public/Q{qid:03d}/{source.name}','input_sha256':entry['input_sha256'],'labels_file':f'labels/{y.name}','labels_sha256':entry['labels_sha256']})
    # All future generic operator templates are retained verbatim; V scores are sealed
    # from further D development until its methods have frozen.
    shutil.copyfile(lab.RUN/'preflight/approved-source-protocol.md',root/'generic-templates-source.md')
    plan={'operator':22,'frozen_at':time.time(),'seed':20261130,'tasks':tasks,'selector':{'admitted_regions':[],'action':'baseline9B','reason':'No D region satisfied combined quality/cost/support requirements; do not select a raw arm after seeing V.'},'arms':['baseline','joint-quarter','single-quarter'],'fraction':.25,'online_gold_labels':False,'online_profiling_calls':0,'max_generation_attempts':20000,'max_device_seconds':10800,'warmup_attempts':8,'repeats':1,'repeat_limit_reason':'Three full-domain paired trials exceed the 20000-call cap; full coverage and matched controls take priority. One timing cannot establish a cost confidence interval.','quality_tolerance':.005,'weights':[[1,1],[1,5],[5,1]],'bootstrap':2000,'family_alpha':.05/22,'minimum_groups':20,'cache':'warm shared 9B, cold BGE per query, prefix cache disabled','runtime_code':'immutable code snapshot and read-only policy; no labels or historical outputs mounted','V_feedback':'publish in a separate validation document; scores/answers not exposed to later D development','stop':'budget, terminal service/action failure, or all planned arms complete; never stop for a favorable result','generic_templates_sha256':lab.sha(root/'generic-templates-source.md')}
    files={str(p.relative_to(root)):lab.sha(p) for folder in [code,policy,public,labels] for p in folder.rglob('*') if p.is_file()}
    plan['file_hashes']=files
    lab.dump(root/'freeze.json',plan)
    lab.dump(root/'public-status.json',{'operator':22,'phase':'frozen','V_scoring_feedback_exposed':False,'tasks':len(tasks),'N':sum(t['N'] for t in tasks),'freeze_sha256':lab.sha(root/'freeze.json')})
    lab.dump(lab.RUN/'validation-feedback-policy.json',{'rule':'Do not read validation scored reports, per-item labels, answers or validation document while later operators are being developed. Inspect only public-status.json and process handles. Runtime/evaluation errors may be diagnosed without opening labels or scores.','validation_document':'docs/experiments/2026-12-01-operator-zoo-independent-validation.md','until':'all remaining D methods frozen; final catalog reconciliation','authorization':'User-approved sequential exploration; keep original generic templates and all limits fixed. No per-operator reapproval.'})
    print(json.dumps({'operator':22,'frozen':True,'tasks':len(tasks),'N':sum(t['N'] for t in tasks),'checkpoint_files_verified':len(model_files),'feedback':'sealed'}))


if __name__=='__main__':main()
