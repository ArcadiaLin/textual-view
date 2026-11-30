import unittest
import numpy as np
from scipy.sparse import csr_matrix

from features import bm25,tokens
from metrics import buckets,summary
from sampling import allocate,cp,srs,stratified_total
from tricks import minspan,structural
from semstats_adapter import make_plan,estimate
from routing_reuse import route
from progressive import execute


class LexicalTest(unittest.TestCase):
    def test_bm25_length_normalization_and_empty_query(self):
        counts=csr_matrix([[1,0],[1,9],[0,3]])
        lengths=np.array([1,10,3])
        neutral=bm25(counts,lengths,{0:1},b=0)
        normalized=bm25(counts,lengths,{0:1},b=1)
        self.assertEqual(neutral[0],neutral[1]);self.assertGreater(normalized[0],normalized[1])
        np.testing.assert_equal(bm25(counts,lengths,{}),np.zeros(3))

    def test_tie_expectation_and_empty_positive_population(self):
        result=summary([0,1,1,0],[0,0,0,0],['a','b','c','d'])
        self.assertEqual(result['curves']['0.5']['tie_expected_recall'],.5)
        self.assertIsNone(summary([0,0],[1,0],['a','b'])['auc'])
        self.assertIsNone(summary([0,0],[1,0],['a','b'])['curves']['0.5']['recall'])

    def test_buckets_cover_every_row_and_preserve_ties(self):
        scores=np.array([0,0,0,.1,.1,.5,.9,.9])
        labels,rows=buckets(np.arange(8)%2,scores)
        self.assertEqual(sum(r['n']for r in rows),8)
        for value in set(scores):self.assertEqual(len(set(labels[scores==value])),1)

    def test_span_requires_all_groups_and_handles_overlap(self):
        self.assertEqual(minspan(['wood','safe','glue'],[{'wood'},{'glue'}]),3)
        self.assertEqual(minspan(['wood','safe'],[{'wood'},{'glue'}]),0)
        self.assertEqual(minspan(['wood'],[{'wood'},{'wood'}]),1)

    def test_structured_rank_and_missing_brand(self):
        self.assertEqual(structural(10,{'details_json':'{"Best Sellers Rank":{"large":999,"small":100}}'},'')['parser'],1)
        self.assertEqual(structural(37,{'details_json':'{"Manufacturer":"A"}'},'')['parser'],0)
        self.assertEqual(structural(11,{'details_json':'{"Item Weight":"176 ounces"}'},'')['parser'],1)

    def test_allocation_and_binomial_zero_is_not_zero_risk(self):
        allocation=allocate([2,10,100],20)
        self.assertEqual(allocation.sum(),20)
        self.assertTrue(np.all(allocation>0));self.assertTrue(np.all(allocation<=[2,10,100]))
        lo,hi=cp(0,30,.05)
        self.assertEqual(lo,0);self.assertGreater(hi,.1)

    def test_adaptive_pilot_independent_main_is_unbiased(self):
        y=np.array([1]*4+[0]*16);groups=[np.arange(10),np.arange(10,20)];values=[]
        for seed in range(3000):
            rng=np.random.default_rng(seed);pilot=srs(groups,[2,2],rng)
            p=np.array([(y[s].sum()+.5)/(len(s)+1)for s in pilot])
            ns=allocate([10,10],8,np.array([10,10])*np.sqrt(p*(1-p)))
            values.append(stratified_total(y,groups,srs(groups,ns,rng)))
        self.assertAlmostEqual(float(np.mean(values)),4,delta=.12)

    def test_adapter_preserves_zero_region_and_exact_budget(self):
        scores=np.array([0]*80+list(range(1,21)));groups,candidates=make_plan(scores,16)
        self.assertEqual(candidates,set(range(100)))
        self.assertEqual(sum(len(g['rows'])for g in groups),16)
        self.assertEqual(set(i for g in groups for i in g['members']),set(range(100)))
        census,_=make_plan(scores,100)
        self.assertAlmostEqual(estimate(census,[0]*80+[1]*20),20)

    def test_progressive_routing_preserves_known_facts(self):
        y=np.array([1]*190+[0]*10)
        result=route(y,[np.arange(190),np.arange(190,200)],128,42)
        self.assertTrue(result['known_positives_preserved'])
        self.assertEqual(result['total_unique_oracle']+result['saved_vs_full'],len(y))
        self.assertLessEqual(result['missed_positive'],result['rejected_unknown'])

    def test_global_confidence_pool_can_accept_a_homogeneous_population(self):
        result=execute(np.ones(500,dtype=int),np.zeros(500),128,42,'positive_first')
        self.assertTrue(result['known_facts_preserved'])
        self.assertEqual(result['oracle_unique']+result['saved'],500)
        self.assertEqual(result['missed_positive'],0)
        self.assertEqual(result['false_positive'],0)
        self.assertGreater(result['saved'],300)


if __name__=='__main__':unittest.main()
