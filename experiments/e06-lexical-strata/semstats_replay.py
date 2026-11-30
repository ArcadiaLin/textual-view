"""Replay E1's FROZEN SemStats plans using E2 labels; isolate index/sampling errors.

No teacher or MLP is run. Original E1 whole-record proxies and original query
paraphrases are preserved, so this is a diagnostic, not a field-matched rebuild.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from semstats_adapter import make_plan,estimate
from prepare import ROOT,E2,sha,snapshot


def qerror(est,true):return max(max(1,est),max(1,true))/min(max(1,est),max(1,true))


def run(root):
    out=root/'semstats-replay';out.mkdir(exist_ok=False);snapshot(out)
    old=ROOT/'experiments/semstats-semceb-sf1000';labels=pd.read_parquet(E2/'outputs/dataset/filter_labels.parquet');rows=[];hashes={}
    for table in ['products','reviews']:
        records_path=old/f'data/{table}/corpus/records.jsonl';query_path=old/f'data/{table}/queries/single.json'
        plan_path=old/f'workspace/{table}_sf1000/runs/run1/estimates/eval_mlp/plans_single.json';index_path=old/f'workspace/{table}_sf1000/runs/run1/index/index.json'
        for p in [records_path,query_path,plan_path,index_path]:hashes[str(p.relative_to(ROOT))]=sha(p)
        records=list(map(json.loads,records_path.read_text().splitlines()));source=pd.read_parquet(E2/f'data/slices/{table}_sf1000.parquet')
        assert len(records)==len(source)
        mapping={}
        for record,(_,row)in zip(records,source.iterrows()):
            check=['product_title']if table=='products'else['review_title','review_text','asin','user_id']
            assert all(str(record['fields'][c])==str(row[c])for c in check),'Row order/content changed; explicit remapping needed'
            mapping[record['doc_id']]=str(row.doc_id)
        plans=json.loads(plan_path.read_text())['rows'];queries=json.loads(query_path.read_text());index=json.loads(index_path.read_text())['node_to_docs']
        assert len(plans)==len(queries)
        for plan,query in zip(plans,queries):
            assert plan['query']==query['query'];qid=query['query_id']
            ymap=labels[labels.query_id==qid].set_index('left_doc_id').verdict.to_dict();truth=sum(ymap.values())
            nodes=plan['fallback_nodes']if plan['fallback']else plan['nodes']
            cand=set(d for node in nodes for d in index.get(node,[]))
            if not cand:cand=set(mapping)
            assert len(cand)==plan['cand_size']
            est=sum(sum(w*ymap[mapping[doc]]for doc,w in zip(g['docs'],g['w']))for g in plan['groups'])
            sampled=[doc for g in plan['groups']for doc in g['docs']];unique=len(set(sampled))
            a=dict(np.load(root/f'Q{qid:03d}'/'features.npz'));meta=json.loads((root/f'Q{qid:03d}'/'meta.json').read_text())
            lexical={}
            for method in ['anchor_bm25_k1.2','char_anchor']:
                scores=a['X'][:,meta['features'].index(method)];estimates=[]
                for seed in range(200):
                    groups,_=make_plan(scores,unique,20261130+seed)
                    estimates.append(estimate(groups,a['y']))
                lexical[method]={'matched_unique_budget':unique,'mc_rmse':float(np.sqrt(np.mean((np.array(estimates)-truth)**2))),
                                 'mean_qerror':float(np.mean([qerror(x,truth)for x in estimates])),'repetitions':200}
            covered=sum(ymap[mapping[d]]for d in cand)
            rows.append({'qid':qid,'truth':int(truth),'candidate_population':len(cand),'candidate_positives':int(covered),
                         'candidate_recall':covered/truth if truth else None,'draws':len(sampled),'unique_judgments':unique,
                         'frozen_plan_estimate_with_E2_labels':est,'qerror':qerror(est,truth),'lexical':lexical})
    (out/'analysis.json').write_text(json.dumps(rows,indent=2))
    (out/'manifest.json').write_text(json.dumps({'old_input_hashes':hashes,'old_semstats_commit':'0ee9952115d1a3f40eece0df28d8b4b182a9da2b',
        'source_hashes':{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},
        'comparison':'Original single fixed sample vs 200 lexical replays matched to realized UNIQUE labels; diagnostic, not a repeated fixed-budget SemStats experiment.'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
