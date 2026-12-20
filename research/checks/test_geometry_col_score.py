"""Test inference and decision rules on synthetic four-corner response panels."""
import unittest
import numpy as np
from research.geometry import col_score as s
from .test_geometry_col_metrics import example


def example_panel():
    rng=np.random.default_rng(2026)
    top=np.repeat([0,20],[8,24])
    pos=np.tile(np.arange(4),8)
    G=np.empty((32,12,2,8,8))
    for i in range(32):
        # 20% conditional energy in the first two coordinates, 80% outside.
        M=example(np.array([1.,1.,1.,2.]),np.array([1.,0.,1.,0.]),np.zeros(4))
        X=np.tile(M,(2,1))*rng.uniform(.95,1.1)
        G[i,:,0]=X@X.T
        G[i,:,1]=X[:,:2]@X[:,:2].T
    return G,top,pos


class TestPanel(unittest.TestCase):
    def test_prefixes_and_decision(self):
        G,depth,pos=example_panel()
        rows,blocks,tests,decisions=s.tables(G,depth,pos,draws=50)
        stats={(r['top_mm'],r['presses'],r['space'],r['corner'],r['metric']):r for r in rows}
        r=stats[(20,12,'comparison','average','ratio')]
        np.testing.assert_allclose([r[k] for k in ('mean','hi','lo')],.2)
        self.assertEqual(decisions['basis'],'trial')
        self.assertEqual(decisions['dense_cosine'],'below threshold')
        self.assertEqual(len(blocks),32*4*3)
        self.assertEqual(len(tests),2*4*3)
        metric=lambda t: stats[(20,t,'dense','average','q_v')]['mean']
        self.assertAlmostEqual(metric(12),12*metric(1))

    def test_noise_cannot_trigger(self):
        G,depth,pos=example_panel()
        G[:,:,:,:4,4:]*=-1
        G[:,:,:,4:,:4]*=-1
        rows,blocks,tests,decisions=s.tables(G,depth,pos,draws=50)
        self.assertEqual(decisions['basis'],'unresolved')
        self.assertEqual(decisions['dense_cosine'],'unresolved')

    def test_complement_without_contrast(self):
        G,depth,pos=example_panel()
        X=np.tile(example(np.array([1.,1.,2.]),np.array([1.,0.,0.]),np.zeros(3)),(2,1))
        G[:,:,0]=X@X.T
        G[:,:,1]=X[:,:2]@X[:,:2].T
        _,_,_,decision=s.tables(G,depth,pos,draws=50)
        self.assertAlmostEqual(decision['ratio']['mean'],.2)
        self.assertEqual(decision['basis'],'unresolved')

    def test_stratification(self):
        p=np.repeat(np.arange(4),6)
        w=s.resample(p,np.random.default_rng(20),200)
        self.assertEqual(w.shape,(201,24))
        for v in range(4):
            np.testing.assert_allclose(w[:,p==v].sum(1),.25)
        np.testing.assert_allclose(w[0],1/24)
