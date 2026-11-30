"""Apply the paper's actual cost structure AFTER semantic factors are materialized."""
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import sys
import time

from algorithms import budget_dp, optimize_convolution, reconstruct, splits
from factors import hash_join, materialized
from offline import Query, inputs, sha


def plan(query):
    factors=[[{a:i,b:j}for i,j in product(range(query.domain),repeat=2)if query.matrices[q][i][j]]for q,a,b in query.edges]
    n=len(factors)
    @lru_cache(None)
    def rows(s):
        indices=[i for i in range(n)if s>>i&1]
        result=factors[indices[0]]
        for i in indices[1:]:
            result,_=hash_join(result,factors[i])
        return result
    cards={s:len(rows(s))for s in range(1,1<<n)}
    @lru_cache(None)
    def dp(s):
        if s.bit_count()==1:
            return 0,s
        options=[]
        for a,b in splits(s):
            left,right=dp(a),dp(b)
            options.append((cards[s]+left[0]+right[0],(left[1],right[1])))
        return min(options,key=lambda x:x[0])
    modes={s:[(cards[s],0)]for s in cards}
    before=time.perf_counter();bottleneck=optimize_convolution(modes,n,0);seconds=time.perf_counter()-before
    assert bottleneck==min(budget_dp(modes,n,0)[-1])
    witness=reconstruct(modes,n,0,bottleneck)
    def witness_tree(t):
        return t if isinstance(t,int)else(witness_tree(t['left']),witness_tree(t['right']))
    def execute(tree):
        if isinstance(tree,int):
            r=factors[tree.bit_length()-1]
            return r, {'merges':0,'hash_rows':0,'peak_relation':len(r)}
        left,l=execute(tree[0]);right,r=execute(tree[1]);result,work=hash_join(left,right)
        return result,{'merges':l['merges']+r['merges']+work['matching_pairs'],
                       'hash_rows':l['hash_rows']+r['hash_rows']+work['index_rows']+work['probe_rows'],
                       'peak_relation':max(len(result),l['peak_relation'],r['peak_relation'])}
    results={}
    for method,tree in [('cout',dp((1<<n)-1)[1]),('cmax_convolution',witness_tree(witness))]:
        final,work=execute(tree)
        assert {tuple(row[i]for i in range(query.n))for row in final}==set(query.rows((1<<query.n)-1))
        results[method]={'tree':tree,'work':work,'final_rows':len(final)}
    return {'factor_subset_cards':cards,'semantic_build':materialized(query)['semantic_fact_builds'],
            'fixed_factor_order':materialized(query),'plans':results,'cout_optimum':dp((1<<n)-1)[0],
            'cmax_optimum_internal_rows':bottleneck,'convolution_planning_seconds':seconds,
            'conditions':'All factors already exact and stable; scalar c(S) is join-output cardinality. Cmax excludes leaves; measured peak_relation includes leaves. Neither is peak live bytes or makespan.'}


if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False);data=inputs()
    cases=[('repeated_detail_chain4',4,[(64,0,1),(64,1,2),(64,2,3)]),
           ('distinct_material_detail_chain3',3,[(63,0,1),(64,1,2)]),
           ('clique_mixed4',4,[(64,0,1),(67,0,2),(64,0,3),(67,1,2),(64,1,3),(67,2,3)])]
    report={'input':data,'source_hashes':{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},
            'results':{name:plan(Query(n,edges,data['matrices']))for name,n,edges in cases}}
    (out/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({name:{k:v for k,v in r.items()if k not in ['factor_subset_cards','fixed_factor_order']}for name,r in report['results'].items()},indent=2))
