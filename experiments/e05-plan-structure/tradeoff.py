"""Add candidate tuple work/memory constraints to the exact fixed-output memo."""
from functools import lru_cache
import json
from math import inf
from pathlib import Path
import sys

from algorithms import splits
from offline import Query, inputs, sha


def solve(query, weight, cap):
    @lru_cache(None)
    def dp(s):
        if s.bit_count()==1:
            return {'objective':0,'calls':0,'candidate_work':0,'peak_candidates':0,'tree':s}
        choices=[]
        for a,b in splits(s):
            if a>b:
                continue
            work=len(query.rows(a))*len(query.rows(b))
            if work>cap:
                continue
            l,r=dp(a),dp(b)
            if l is None or r is None:
                continue
            for facts,order in query.kernels(a,b):
                calls=l['calls']+r['calls']+len(facts)
                total_work=l['candidate_work']+r['candidate_work']+work
                choices.append({'objective':calls+weight*total_work,'calls':calls,'candidate_work':total_work,
                    'peak_candidates':max(work,l['peak_candidates'],r['peak_candidates']),
                    'tree':(l['tree'],r['tree'],order)})
        return min(choices,key=lambda c:c['objective'])if choices else None
    return dp((1 << query.n)-1)


if __name__=='__main__':
    output=Path(sys.argv[1]);output.mkdir(parents=True,exist_ok=False)
    data=inputs();q=Query(4,[(64,0,1),(64,1,2),(64,2,3)],data['matrices'])
    rows=[]
    for weight in [0,.01,.1,1]:
        for cap in [128,512,4096]:
            rows.append({'tuple_weight':weight,'candidate_cap':cap,'plan':solve(q,weight,cap)})
    result={'input':data,'source_hashes':{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},
            'work_model':'one unit per pre-predicate candidate tuple at each node; simplified CPU proxy, not measured time',
            'risk':'exact fixed-label semantics only','results':rows}
    (output/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps([{**r,'plan':{k:v for k,v in r['plan'].items()if k!='tree'}if r['plan']else None}for r in rows],indent=2))
