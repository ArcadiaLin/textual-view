"""Freeze exact fields, record-group splits and label-free feature arrays."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse import save_npz

from features import ANCHORS,View
from metrics import hashed,summary,buckets

ROOT=Path(__file__).resolve().parents[2]
E2=ROOT/'experiments/e02-semceb-oracle'
sys.path.insert(0,str(E2/'src'))
from prompts import extract_filter_columns,render_field_value,PLACEHOLDER_RE


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(out):
    d=out/'source';d.mkdir(exist_ok=True)
    for p in Path(__file__).parent.glob('*.py'):
        shutil.copyfile(p,d/p.name)


def prepare(out):
    out.mkdir(parents=True,exist_ok=False);snapshot(out)
    paths=[E2/'data/queries_89.jsonl',E2/'outputs/dataset/filter_labels.parquet',E2/'outputs/dataset/dataset_manifest.json',
           E2/'data/slices/products_sf1000.parquet',E2/'data/slices/reviews_sf1000.parquet',E2/'src/prompts.py']
    labels=pd.read_parquet(paths[1]);assert len(labels)==226365
    assert set(labels.verdict)=={0,1}and not labels.duplicated(['query_id','left_doc_id']).any()
    assert labels.run_fingerprint.nunique()==1 and labels.prompt_version.nunique()==1
    queries=[{k:v for k,v in q.items()if k!='embeddings'}for q in map(json.loads,paths[0].read_text().splitlines())if q['op']=='filter']
    assert len(queries)==49 and set(ANCHORS)=={q['id']for q in queries}
    tables={name:pd.read_parquet(E2/f'data/slices/{name}.parquet')for name in ['products_sf1000','reviews_sf1000']}
    manifest={'time_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
              'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'input_hashes':{str(p.relative_to(ROOT)):sha(p)for p in paths},'python':platform.python_version(),
              'packages':{x:importlib.metadata.version(x)for x in ['numpy','scipy','scikit-learn','pandas','nltk']},
              'protocol_sha256':sha(Path(__file__).with_name('PROTOCOL.md')),'seed':20261130,
              'source_hashes':{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},
              'label_protocol':{'run_fingerprint':str(labels.run_fingerprint.iloc[0]),'prompt_version':str(labels.prompt_version.iloc[0])},
              'scope':'exploratory; transductive unlabelled IDF; no query test labels used for feature construction'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    views={};reports=[];metas=[];all_start=time.perf_counter()
    for q in queries:
        before=time.perf_counter();qid=q['id'];table=tables[q['left_table']];cols=extract_filter_columns(q)
        key=(q['left_table'],tuple(cols))
        texts=['\n'.join(render_field_value(c,row[c])for c in cols)for _,row in table.iterrows()]
        if key not in views:
            start=time.perf_counter();view=View(texts);view_seconds=time.perf_counter()-start
            view_name=f'view{len(views):02d}';views[key]=(view,view_name,view_seconds)
            d=out/view_name;d.mkdir();save_npz(d/'word_tfidf.npz',view.word_matrix)
            (d/'vocabulary.json').write_text(json.dumps(view.word.get_feature_names_out().tolist()))
        view,view_name,view_seconds=views[key]
        query=PLACEHOLDER_RE.sub('',q['filter'])
        features=view.build(query,ANCHORS[qid]);names=list(features);X=np.column_stack([features[name]for name in names])
        lookup=labels[labels.query_id==qid].set_index('left_doc_id')
        assert set(lookup.index)==set(table.doc_id)
        y=lookup.loc[table.doc_id,'verdict'].to_numpy(dtype=np.int8)
        ids=np.array(table.doc_id.astype(str),dtype=str);groups=np.array(table.parent_asin.astype(str),dtype=str)
        split=np.array(['train'if (h:=hashed('groups:20261130:'+g)%10)<5 else 'validation'if h<7 else 'test'for g in groups])
        query_split='verification'if hashed('queries:20261130:'+str(qid))%3==0 else 'development'
        d=out/f'Q{qid:03d}';d.mkdir()
        np.savez_compressed(d/'features.npz',X=X,y=y,ids=ids,groups=groups,split=split,
                            prompt_tokens=lookup.loc[table.doc_id,'prompt_tokens'].to_numpy(),completion_tokens=lookup.loc[table.doc_id,'completion_tokens'].to_numpy())
        meta={'qid':qid,'query':query,'anchor':ANCHORS[qid],'query_split':query_split,'table':q['left_table'],'columns':cols,
              'features':names,'view':view_name,'n':len(y),'positive':int(y.sum()),
              'splits':{s:{'n':int((split==s).sum()),'positive':int(y[split==s].sum())}for s in ['train','validation','test']},
              'feature_seconds':time.perf_counter()-before,'view_build_seconds':view_seconds}
        (d/'meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2));metas.append(meta)
        for name in names:
            _,rows=buckets(y,features[name])
            reports.append({'qid':qid,'method':name,'query_split':query_split,'full':summary(y,features[name],ids),
                            'test':summary(y[split=='test'],features[name][split=='test'],ids[split=='test']),'buckets':rows})
        print(json.dumps({'qid':qid,'n':len(y),'positive':int(y.sum()),'view':view_name,'seconds':round(time.perf_counter()-before,2)}),flush=True)
    (out/'queries.json').write_text(json.dumps(metas,ensure_ascii=False,indent=2))
    (out/'rankings.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))
    (out/'timing.json').write_text(json.dumps({'total_seconds':time.perf_counter()-all_start,
            'unique_views':len(views),'view_build_seconds':sum(v[2]for v in views.values()),'no_model_http':True},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();prepare(a.output)
