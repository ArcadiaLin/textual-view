"""Fixed-label planning replay plus independent algebra checks; no live inference."""
import argparse
from functools import lru_cache
import hashlib
from itertools import permutations, product
import json
from pathlib import Path
import platform
import random
import subprocess
import time

from algorithms import budget_dp, feasible_counts, optimize_convolution, reconstruct, splits

ROOT = Path(__file__).resolve().parents[2]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Query:
    def __init__(self, n, edges, matrices, domain=8):
        self.n, self.edges, self.matrices, self.domain = n, edges, matrices, domain

    @lru_cache(None)
    def rows(self, s):
        aliases = [i for i in range(self.n) if s >> i & 1]
        result = []
        for values in product(range(self.domain), repeat=len(aliases)):
            row = dict(zip(aliases, values))
            if all(self.matrices[q][row[a]][row[b]] for q,a,b in self.edges if a in row and b in row):
                result.append(tuple(row.get(i, -1) for i in range(self.n)))
        return tuple(result)

    @lru_cache(None)
    def kernels(self, a, b):
        """All crossing predicate orders. Facts are canonical qid+ordered record IDs.

        Within a node, evaluate each unique pair once; gate later predicates on
        surviving FULL tuples. Never substitute projected existence for triples.
        """
        cross = [e for e in self.edges if (a >> e[1] & 1 and b >> e[2] & 1) or (b >> e[1] & 1 and a >> e[2] & 1)]
        candidates = tuple(tuple(max(x,y) for x,y in zip(l,r)) for l,r in product(self.rows(a), self.rows(b)))
        options = []
        for order in permutations(cross):
            remaining, facts = candidates, set()
            for q, left, right in order:
                facts.update((q,row[left],row[right]) for row in remaining)
                remaining = tuple(row for row in remaining if self.matrices[q][row[left]][row[right]])
            assert set(remaining) == set(self.rows(a | b))
            options.append((frozenset(facts), order))
        return options

    def solve(self, model='calls', cards=None):
        @lru_cache(None)
        def dp(s):
            if s.bit_count() == 1:
                return 0, s, frozenset()
            choices = []
            for a,b in splits(s):
                if a > b:
                    continue
                left, right = dp(a), dp(b)
                for facts, order in self.kernels(a,b):
                    if model == 'calls':
                        cost = left[0]+right[0]+len(facts)
                    elif model == 'scalar_cache':
                        cost = len(left[2] | right[2] | facts)
                    else:
                        cost = left[0]+right[0]+(cards[s] if cards else len(self.rows(s)))
                    choices.append((cost, (left[1],right[1],order), left[2]|right[2]|facts))
            return min(choices, key=lambda x: x[0])
        value, tree, facts = dp((1 << self.n)-1)
        return {'objective': value, 'tree': tree, 'distinct_facts': len(facts),
                'cold_node_calls': self.tree_calls(tree), 'frontier_entries': dp.cache_info().currsize}

    def tree_calls(self, tree):
        if isinstance(tree,int):
            return 0
        l,r,order = tree
        def mask(t):
            return t if isinstance(t,int) else mask(t[0]) | mask(t[1])
        facts = next(f for f,o in self.kernels(mask(l),mask(r)) if o == order)
        return self.tree_calls(l)+self.tree_calls(r)+len(facts)

    def exact_cache(self):
        """Retain all distinct fact sets per S; exact small memo, no scalar pruning."""
        @lru_cache(None)
        def dp(s):
            if s.bit_count() == 1:
                return {frozenset(): s}
            states = {}
            for a,b in splits(s):
                if a > b:
                    continue
                for lf,lt in dp(a).items():
                    for rf,rt in dp(b).items():
                        for facts, order in self.kernels(a,b):
                            states.setdefault(lf|rf|facts, (lt,rt,order))
            return states
        states = dp((1 << self.n)-1)
        facts = min(states,key=len)
        return {'objective': len(facts), 'tree': states[facts], 'root_cache_states': len(states),
                'states_by_subset': {str(s):len(dp(s)) for s in range(1,1 << self.n)}}


def inputs():
    source = ROOT/'runs/semantic-capabilities/v1/tasks.json'
    tasks = json.loads(source.read_text())
    ids = sorted({t['left_doc_id'] for t in tasks if t['query_id']==63})
    matrices = {}
    for q in [63,64,67]:
        lookup = {(t['left_doc_id'],t['right_doc_id']): t['label_qwen'] for t in tasks if t['query_id']==q}
        assert len(lookup)==64 and all(x in [0,1] for x in lookup.values())
        matrices[q] = [[lookup[(a,b)] for b in ids] for a in ids]
    return {'source': str(source.relative_to(ROOT)), 'sha256': sha(source), 'ids':ids, 'matrices':matrices}


def counterexamples():
    # Same |E1|, |E2| and domains. A chain count depends on shared-variable degree alignment.
    cases = {'aligned': ([(0,0),(1,0)],[(0,0),(0,1)]),
             'disjoint_support': ([(0,0),(1,0)],[(1,0),(1,1)])}
    cardinality = {}
    for name,(a,b) in cases.items():
        triples = [(r,s,t) for r,s in a for s2,t in b if s==s2]
        cardinality[name] = {'edge_sizes':[len(a),len(b)], 'chain_size':len(triples),
                             'independent_cartesian_size':len(a)*len(b), 'projected_RT_pairs':len({(r,t) for r,s,t in triples})}
    # Same intermediate count but different S-support: all R share S vs distinct S.
    supports = {name:{'tuples':len(rows), 'distinct_s':len({s for r,s in rows}),
                      'next_pair_calls_for_T8':8*len({s for r,s in rows})}
                for name,rows in {'concentrated':[(r,0) for r in range(8)],
                                  'spread':[(0,s) for s in range(8)]}.items()}
    # More expensive local artifact avoids 100 later cost; scalar subset memo discards it.
    artifact = {'cheap_local':{'local':1,'later':100,'total':101},
                'materialized_local':{'local':3,'later':0,'total':3}}
    return {'degree_correlation':cardinality,'cardinality_not_support':supports,'artifact_state':artifact}


def planning(data):
    mat = data['matrices']
    cases = [
        ('chain_material_detail',3,[(63,0,1),(64,1,2)]),
        ('chain_detail_difference',3,[(64,0,1),(67,1,2)]),
        ('triangle_detail',3,[(64,0,1),(64,1,2),(64,0,2)]),
        ('star_material',4,[(63,0,1),(63,0,2),(64,0,3)]),
        ('chain_detail4',4,[(64,0,1),(64,1,2),(64,2,3)]),
        ('clique_mixed4',4,[(64,0,1),(67,0,2),(64,0,3),(67,1,2),(64,1,3),(67,2,3)])]
    results = []
    for name,n,edges in cases:
        q = Query(n,edges,mat)
        exact = q.solve()
        cout = q.solve('cout')
        cached = q.exact_cache()
        scalar = q.solve('scalar_cache')
        result = {'name':name,'n':n,'edges':edges,'final_rows':len(q.rows((1 << n)-1)),
                  'cards':{str(s):len(q.rows(s)) for s in range(1,1 << n)},
                  'call_dp':exact,'cout_dp':cout,'exact_fact_cache':cached,'scalar_cache_dp':scalar}
        marginals = {qid:sum(map(sum,mat[qid]))/64 for qid,_,_ in edges}
        def independence_cards(selectivities):
            return {s:8**s.bit_count() * __import__('math').prod(selectivities[e[0]] for e in edges if s>>e[1]&1 and s>>e[2]&1)
                    for s in range(1,1 << n)}
        result['oracle_marginal_independence'] = q.solve('cout',independence_cards(marginals))
        sample_results = {}
        for budget in [8,16,32]:
            replay = []
            for seed in range(20):
                rng = random.Random(20261129+seed)
                sels = {}
                for qid in sorted(marginals):
                    indices = rng.sample(range(64),budget)
                    sels[qid] = sum(mat[qid][i//8][i%8] for i in indices)/budget
                p = q.solve('cout',independence_cards(sels))
                replay.append(p['cold_node_calls'])
            sample_results[str(budget)] = {'profiling_calls':budget*len(marginals),
                'reuse_credited':False,'mean_execution_calls':sum(replay)/len(replay),
                'min_execution_calls':min(replay),'max_execution_calls':max(replay),
                'estimator':'uniform without replacement per canonical predicate, independence of edge labels; seed 20261129..20261148'}
        result['sampling'] = sample_results
        results.append(result)
    return results


def algebra():
    rng = random.Random(20261129)
    rows = []
    for budget in [0,3]:
        for n in ([4,6,8,10,12] if budget==0 else [4,6,8]):
            modes = {s: [(rng.randrange(1,101),0)] if budget==0 else [(rng.randrange(1,60),1),(rng.randrange(60,101),0)]
                     for s in range(1,1 << n)}
            started = time.perf_counter(); naive = min(budget_dp(modes,n,budget)[-1]); naive_s = time.perf_counter()-started
            started = time.perf_counter(); fast = optimize_convolution(modes,n,budget); fast_s = time.perf_counter()-started
            assert naive == fast
            # Verify EVERY intermediate count and resource at the selected threshold.
            assert feasible_counts(modes,n,budget,fast,False) == feasible_counts(modes,n,budget,fast,True)
            witness = reconstruct(modes,n,budget,fast)
            rows.append({'n':n,'risk_budget':budget,'modes':1 if budget==0 else 2,
                         'naive_optimum':naive,'convolution_optimum':fast,'naive_seconds':naive_s,
                         'convolution_seconds':fast_s,'witness':witness,
                         'ordered_split_count':sum(2**s.bit_count()-2 for s in range(1,1 << n))})
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    data=inputs()
    report={'counterexamples':counterexamples(),'planning':planning(data),'algebra':algebra()}
    metadata={'seed':20261129,'python':platform.python_version(),'platform':platform.platform(),
              'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'source_hashes':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
              'paper_hashes':{name:sha(ROOT/f'references/papers/{name}/source.md') for name in ['2024-DPconv','2024-Setwise']},
              'input':data,'scope':'exploratory fixed-label replay and restricted algebra; no calibrated risk claims'}
    (a.output/'manifest.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    (a.output/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({'queries':[{k:r[k] for k in ['name','final_rows','call_dp','cout_dp','scalar_cache_dp','exact_fact_cache']} for r in report['planning']],
                      'algebra':[{k:v for k,v in r.items() if k!='witness'} for r in report['algebra']]},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
