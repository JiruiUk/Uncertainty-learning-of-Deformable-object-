import unittest
import numpy as np
from research.nlpair import metrics as m
from research.nlpair.design import make


class Metrics(unittest.TestCase):
    def test_linear_and_curved(self):
        x,a,_=make(np.zeros((24,216)))
        rng=np.random.default_rng(101)
        H=rng.normal(size=(192,216))
        y=x[0]@H.T
        C=np.eye(192)
        rec=m.effects(y,y,y@y.T,C,H,x[0])
        for k in range(3):
            v=rec[str(k*10)]
            self.assertAlmostEqual(v['unit_ratio'],1.)
            self.assertAlmostEqual(v['slope_ratio'],1.)
            self.assertAlmostEqual(v['interaction'],0.)
            self.assertAlmostEqual(v['conditional_alpha'],1.)
            self.assertAlmostEqual(v['alpha6'],1.)
            self.assertAlmostEqual(v['unit_change'],0.)
        curved=y.copy()
        curved[8]*=.55
        curved[10]-=.2*y[7]
        v=m.effects(curved,curved,curved@curved.T,C,H,x[0])['10']
        self.assertAlmostEqual(v['unit_ratio'],.55)
        self.assertAlmostEqual(v['conditional_alpha'],.8)
        self.assertGreater(v['interaction'],.05)

    def test_design(self):
        pairs=m.pairs()
        self.assertEqual(len(pairs),24)
        self.assertEqual(pairs['AB10'],(7,9))
        self.assertEqual(pairs['withB20'],(15,14))
        self.assertEqual(pairs['Z10_20_x6'],(7,12))
        r=m.summary(np.ones(24)*1.01,True)
        self.assertAlmostEqual(r['ci'][0],1.01)
        self.assertAlmostEqual(r['ci'][1],1.01)


if __name__=='__main__':
    unittest.main()
