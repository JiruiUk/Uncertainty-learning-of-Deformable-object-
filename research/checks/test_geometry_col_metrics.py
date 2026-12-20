"""Synthetic checks before reducing any new material responses."""
import unittest
import numpy as np
from research.geometry import col_metrics as m


def example(V,C,I):
    return np.array([s*V/2+t*C/2+s*t*I/4 for t in (-1,1) for s in (-1,1)])


class Geometry(unittest.TestCase):
    def setUp(self):
        self.a=np.array([3.,4.,0.])
        self.b=np.array([2.,0.,0.])
        self.i=np.array([0.,0.,1.])

    def test_repeats(self):
        X=example(self.a,self.b,self.i)
        delta=example(self.i,np.zeros(3),np.zeros(3))
        M=np.vstack([X+delta+30.,X-delta-2.])
        R=m.project(M@M.T)
        A=m.signals(R)
        self.assertAlmostEqual(A['raw_v'],26.)
        self.assertAlmostEqual(A['floor_v'],2.)
        self.assertAlmostEqual(A['v'],24.)
        self.assertAlmostEqual(A['c'],4.)
        self.assertAlmostEqual(A['vc'],6.)
        self.assertAlmostEqual(A['interaction'],1.)
        self.assertAlmostEqual(A['diagonal'],16.)
        self.assertAlmostEqual(A['q_v'],15.)
        self.assertAlmostEqual(A['holdout_raw'],17.)

    def test_angle_and_corners(self):
        X=np.tile(example(self.a,self.b,self.i),(2,1))
        R=m.project(X@X.T)
        a=m.signals(R)
        self.assertAlmostEqual(a['cos'],.6)
        self.assertAlmostEqual(a['q_v'],16.)
        self.assertAlmostEqual(a['q_c'],2.56)
        self.assertAlmostEqual(a['lambda_min'],np.linalg.eigvalsh([[25.,6.],[6.,4.]])[0])
        for h in range(4):
            t=m.corner(R,h)
            l=X[2*(h//2)+1]-X[2*(h//2)]
            r=X[h%2+2]-X[h%2]
            self.assertAlmostEqual(m.signals(t)['vc'],l@r)

    def test_bad_cross(self):
        X=example(self.a,self.b,self.i)
        Y=np.vstack([X,-X])
        a=m.signals(m.project(Y@Y.T))
        self.assertTrue(a['v']<0 and np.isnan(a['q_v']) and np.isnan(a['angle']))
        bad=np.tile(np.array([[1.,2.,0.],[2.,1.,0.],[0.,0.,1.]]),(3,1,1))
        b=m.signals(bad)
        self.assertTrue(np.isnan(b['cos']) and np.isnan(b['q_v']))

    def test_decomposition(self):
        rng=np.random.default_rng(40)
        X=np.tile(rng.normal(size=(13,4,24)),(1,2,1))
        arms=[m.project(y@y.swapaxes(-2,-1)) for y in [X,X[:,:,:8],X[:,:,8:]]]
        s=[m.signals(r) for r in arms]
        d=m.compare(*s)
        np.testing.assert_allclose(d['fixed16']+d['fixed_out'],s[0]['q_v'])
        self.assertTrue((s[1]['q_v']<=d['fixed16']+1e-10).all())
        self.assertTrue((d['ratio']<=1+1e-10).all())

    def test_exact_collinear(self):
        X=np.tile(example(self.b,2*self.b,self.i),(2,1))
        v=m.signals(m.project(X@X.T))
        self.assertAlmostEqual(v['angle'],0.)
        self.assertAlmostEqual(v['q_v'],0.)
        self.assertAlmostEqual(v['lambda_min'],0.)
        self.assertTrue(np.isnan(m.compare(v,v,v)['ratio']))

    def test_validity(self):
        z=np.array([0.,1.,2.,np.nan])
        a=m.interval(z)
        self.assertEqual(a['valid'],2)
        self.assertAlmostEqual(a['lo'],1.025)
        self.assertEqual(m.interval([np.nan,np.nan])['mean'],None)
        self.assertEqual(m.interval([np.nan,np.nan])['lo'],None)
