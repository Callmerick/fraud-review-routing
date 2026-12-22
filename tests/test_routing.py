import json
import unittest
import numpy as np
from src import common as c
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class Routing(unittest.TestCase):
    p = np.array([.1,.49,.95,.24])
    y = np.array([0,1,1,0])
    amt = np.array([10.,20.,30.,40.])

    def test_zero_weight_distinct_scores(self):
        scores = c.defer_scores_two_dim(self.p,self.amt,w=0)
        np.testing.assert_equal(scores.argsort(), self.p.argsort())

    def test_uncertainty(self):
        self.assertEqual(c.defer_scores_ldt(self.p,self.amt).argmax(),1)

    def test_boundaries(self):
        for k,recall in [(0,0),(1,.4),(4,.8)]:
            m=c.evaluate_policy(self.p,self.y,k,.8,self.amt)
            self.assertAlmostEqual(m['recall'],recall)
            self.assertAlmostEqual(m['detected']+m['missed'],2)

    def test_infeasible(self):
        for k,a in [(-1,.8),(5,.8),(1,1.1)]:
            with self.assertRaises(ValueError):
                c.evaluate_policy(self.p,self.y,k,a)

    def test_cost_and_amount(self):
        m=c.evaluate_policy(self.p,self.y,1,.8,self.amt)
        self.assertAlmostEqual(c.total_cost(m,.2),1.4)
        self.assertAlmostEqual(m['amount_capture_rate'],.48)

    def test_archive(self):
        data = json.loads((ROOT/'results/reference/results.json').read_text())
        self.assertEqual(len(data['strategies']), 3)
        self.assertEqual(data['dataset']['n_fraud_test'], 108)

    def test_budgets(self):
        r = json.loads((ROOT/'results/reference/results.json').read_text())
        for rows in r['strategies'].values():
            self.assertEqual(len(rows),6)
            for m in rows:
                self.assertEqual(m['k'],round(85443*m['capacity_ratio']))
                self.assertEqual(m['fraud_deferred']+m['fraud_auto'],108)
                self.assertAlmostEqual(m['missed']+m['detected'],108)

    @unittest.skipUnless((ROOT/'data/raw/creditcard.csv').exists(),'Local CSV required')
    def test_chronology(self):
        df,_,train_y,_,test_y,tr,te,_=c.load_data()
        self.assertEqual((len(df),len(tr),len(te)),(284807,199364,85443))
        self.assertEqual((train_y.sum(),test_y.sum()),(384,108))
        self.assertLessEqual(tr.Time.max(),te.Time.min())
