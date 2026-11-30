import random
import unittest
from itertools import product

from algorithms import (budget_dp, feasible_counts, optimize_convolution,
                        predicate_order_brute, predicate_order_dp, reconstruct, splits)
from offline import Query
from selection import heap_topk
from factors import hash_join, materialized


def enumerate_tree_modes(modes, s):
    """Small independent exhaustive tree/mode enumeration."""
    if s.bit_count() == 1:
        return [(0, 0)]
    result = []
    for a, b in splits(s):
        for l, r, mode in product(enumerate_tree_modes(modes, a), enumerate_tree_modes(modes, b), modes[s]):
            result.append((max(l[0], r[0], mode[0]), l[1]+r[1]+mode[1]))
    return result


class AlgorithmsTest(unittest.TestCase):
    def test_transforms_match_every_state_and_resource(self):
        rng = random.Random(20261129)
        for n in range(2, 8):
            for trial in range(4):
                modes = {s: [(rng.randrange(12), rng.randrange(3)), (rng.randrange(12), 0)] for s in range(1, 1 << n)}
                for gamma in [0, 5, 11]:
                    for budget in [0, 3]:
                        self.assertEqual(feasible_counts(modes,n,budget,gamma,False), feasible_counts(modes,n,budget,gamma,True))
                for budget in [0, 3]:
                    optimum = min(budget_dp(modes,n,budget)[-1])
                    self.assertEqual(optimum, optimize_convolution(modes,n,budget))
                    self.assertIsNotNone(reconstruct(modes,n,budget,optimum))

    def test_brute_tree_modes_not_only_two_dp_variants(self):
        rng = random.Random(240908013)
        n = 4
        modes = {s: [(rng.randrange(20), 1), (rng.randrange(20), 0)] for s in range(1, 1 << n)}
        trees = enumerate_tree_modes(modes, (1 << n)-1)
        for budget in range(5):
            expected = min(cost for cost, r in trees if r <= budget)
            self.assertEqual(expected, optimize_convolution(modes,n,budget))
            for gamma in [5, 12, 19]:
                actual = feasible_counts(modes,n,budget,gamma,True)[-1]
                self.assertEqual(actual, [sum(c <= gamma and r == b for c,r in trees) for b in range(budget+1)])

    def test_predicate_order_matches_all_permutations(self):
        rng = random.Random(20261129)
        for m in range(2, 7):
            labels = [[rng.random() < .6 for _ in range(m)] for _ in range(24)]
            costs = [[rng.randrange(1, 100) for _ in labels] for _ in range(m)]
            self.assertEqual(predicate_order_brute(labels,costs), predicate_order_dp(labels,costs))

    def test_heap_against_ideal_total_order(self):
        rng=random.Random(20261129)
        for n in range(2,33):
            order=list(range(n));rng.shuffle(order)
            for mode in [2,3,5]:
                gen=heap_topk(order,min(n,5),mode)
                try:
                    candidates=next(gen)
                    while True:
                        candidates=gen.send(max(candidates))
                except StopIteration as done:
                    self.assertEqual(done.value, sorted(order,reverse=True)[:5])

    def test_relation_memo_matches_unpruned_tree_enumeration(self):
        rng=random.Random(20261129)
        matrices={q:[[int(rng.random()<.55)for _ in range(3)]for _ in range(3)]for q in [1,2]}
        query=Query(4,[(1,0,1),(2,1,2),(1,2,3)],matrices,domain=3)
        def brute(s):
            if s.bit_count()==1:
                return [(0,frozenset())]
            result=[]
            for a,b in splits(s):
                if a>b:
                    continue
                for left,right,(facts,_)in product(brute(a),brute(b),query.kernels(a,b)):
                    result.append((left[0]+right[0]+len(facts),left[1]|right[1]|facts))
            return result
        all_plans=brute(15)
        self.assertEqual(query.solve()['objective'],min(c for c,f in all_plans))
        self.assertEqual(query.exact_cache()['objective'],min(len(f)for c,f in all_plans))

    def test_factor_join_preserves_bindings_and_witness_multiplicity(self):
        left=[{0:0,1:0},{0:0,1:1}]
        right=[{1:0,2:0},{1:1,2:0}]
        full,_=hash_join(left,right)
        self.assertEqual(len(full),2)
        self.assertEqual(len({(r[0],r[2])for r in full}),1)
        matrices={1:[[0,1,1],[0,0,1],[0,0,0]]}
        q=Query(4,[(1,0,1),(1,1,2),(1,2,3)],matrices,domain=3)
        self.assertEqual(materialized(q)['final_rows'],0)
        self.assertEqual(materialized(q)['semantic_fact_builds'],9)


if __name__ == '__main__':
    unittest.main()
