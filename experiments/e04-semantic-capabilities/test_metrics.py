import unittest

import numpy as np

from api import decision_parse
from decision import binary_questions
from metrics import apply_platt,auc,fit_platt,ranking_disagreements,summary,wilson_upper,hard_summary


class ReliabilityTests(unittest.TestCase):
    def test_boolean_output_does_not_create_a_confidence_measurement(self):
        r=hard_summary([0,1],[0,1])
        self.assertEqual(r['agreement'],1.)
        self.assertNotIn('confidence_checks',r)
        self.assertNotIn('brier',r)

    def test_missing_positive_class_does_not_report_perfect_recall(self):
        r=summary([.01,.02,.03],[0,0,0])
        self.assertIsNone(r['recall'])
        self.assertIsNone(r['auc'])
        self.assertEqual(r['agreement'],1.)

    def test_auc_ties_and_ranking_direction(self):
        self.assertEqual(auc([.8,.5,.5,.1],[1,1,0,0]),.875)
        self.assertEqual(auc([1.,0.],[0,1]),0.)
        self.assertEqual(ranking_disagreements({'a':1.,'b':0.},{'a':0.,'b':1.})['inversion_rate'],1.)

    def test_zero_observed_errors_still_has_nonzero_uncertainty(self):
        self.assertGreater(wilson_upper(0,100),.03)
        self.assertLess(wilson_upper(0,100),.04)
        self.assertIsNone(wilson_upper(0,0))

    def test_platt_is_finite_monotone_and_improves_a_reversed_offset(self):
        x=[-3.,-2.,-1.,1.,2.,3.];y=[0,0,0,1,1,1]
        weights=fit_platt(x,y)
        probabilities=apply_platt(x,weights)
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertGreater(weights[0],0)
        self.assertTrue((np.diff(probabilities)>0).all())
        self.assertLess(np.mean((probabilities-y)**2),.1)


class SemanticEncodingTests(unittest.TestCase):
    def test_binary_choice_reverses_positions_without_changing_event(self):
        q=binary_questions({'rules':'Use supplied evidence only.'})
        f,r=q['binary_choice_forward'],q['binary_choice_reverse']
        self.assertEqual(f['instructions'],r['instructions'])
        self.assertEqual(f['criteria']['opt_00'],r['criteria']['opt_01'])
        self.assertEqual(f['criteria']['opt_01'],r['criteria']['opt_00'])
        self.assertEqual(f['criteria']['opt_00'],q['noul_aligned']['criteria']['true_description'])

    def test_bad_distributions_are_rejected_before_analysis(self):
        payload={'questions':{'a':{'type':'choice','criteria':{'x':'','y':''}}}}
        with self.assertRaises(ValueError):
            decision_parse(payload,{'answers':{'a':{'probabilities':{'x':.9,'y':.9}}}})
        with self.assertRaises(ValueError):
            decision_parse({'questions':{'a':{'type':'noul'}}},{'answers':{'a':{'noul':float('nan')}}})


if __name__=='__main__':unittest.main()
