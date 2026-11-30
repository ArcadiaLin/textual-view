"""Materialize semantic edge factors once, then natural hash-join bound tuples."""
import json
from itertools import product
from pathlib import Path
import sys

from offline import Query, inputs, sha


def hash_join(left, right):
    if not left or not right:
        return [], {'index_rows':len(right),'probe_rows':len(left),'matching_pairs':0}
    shared=sorted(set(left[0])&set(right[0]))
    index={}
    for row in right:
        index.setdefault(tuple(row[a]for a in shared),[]).append(row)
    result=[]
    for row in left:
        for other in index.get(tuple(row[a]for a in shared),[]):
            result.append(row|other)
    return result,{'index_rows':len(right),'probe_rows':len(left),'matching_pairs':len(result)}


def materialized(query):
    unique={qid for qid,a,b in query.edges}
    factors=[[{a:i,b:j}for i,j in product(range(query.domain),repeat=2)if query.matrices[qid][i][j]]
             for qid,a,b in query.edges]
    result=factors[0];stages=[]
    for factor in factors[1:]:
        result,work=hash_join(result,factor)
        stages.append({**work,'output_rows':len(result)})
    expected={tuple(row[i]for i in range(query.n))for row in result}
    assert expected==set(query.rows((1<<query.n)-1))
    return {'semantic_fact_builds':len(unique)*query.domain**2,
            'build_candidate_pairs':len(unique)*query.domain**2,'unique_predicates':sorted(unique),
            'stored_semantic_edges':sum(sum(map(sum,query.matrices[qid]))for qid in unique),
            'bound_factor_rows':[len(f)for f in factors],'hash_stages':stages,
            'matching_tuple_merges':sum(s['matching_pairs']for s in stages),
            'index_and_probe_rows':sum(s['index_rows']+s['probe_rows']for s in stages),
            'final_rows':len(result),'peak_produced_relation_rows':max([len(f)for f in factors]+[s['output_rows']for s in stages]),
            'assumption':'All predicate facts are built over identical base domains; same contract and ordered IDs can be reused across alias bindings. Factor join order here is fixed, not optimized.'}


if __name__=='__main__':
    output=Path(sys.argv[1]);output.mkdir(parents=True,exist_ok=False)
    data=inputs()
    cases=[('repeated_detail_chain4',4,[(64,0,1),(64,1,2),(64,2,3)]),
           ('distinct_material_detail_chain3',3,[(63,0,1),(64,1,2)]),
           ('clique_mixed4',4,[(64,0,1),(67,0,2),(64,0,3),(67,1,2),(64,1,3),(67,2,3)])]
    report={'input':data,'source_hashes':{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},
            'results':{name:materialized(Query(n,edges,data['matrices']))for name,n,edges in cases}}
    (output/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report['results'],ensure_ascii=False,indent=2))
