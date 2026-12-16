import unittest
import numpy as np
from scipy.special import ndtr
from research.nlpair import repeat as r


class TestRepeat(unittest.TestCase):
    def test_subtraction(self):
        w=np.array([1.,-1.,-1.,1.])
        self.assertEqual(r.adjusted(np.eye(4),w,2.),0.)
        self.assertEqual(r.adjusted(np.eye(4),w,3.),-2.)
        self.assertEqual(r.adjusted(np.eye(3),np.array([1.,-2.,1.]),2.),0.)

    def test_transfer(self):
        for a,expect in ((2.,ndtr(1)),(0.,ndtr(-1)),(1.,.5)):
            v=np.array([2.,0.,a])
            c=r.transfer(np.outer(v,v),0,1,2)
            self.assertAlmostEqual(c['A_recall'],expect)
            self.assertAlmostEqual(c['apparent'],ndtr(abs(a-2)/2))
