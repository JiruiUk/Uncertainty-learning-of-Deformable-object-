"""Synthetic two-view tests for paired size and contrast measurements."""
import json
import unittest

import numpy as np

from research.geometry.col_sensor import gram


class SensorTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20123001)
        self.y = rng.normal(size=(8,2,720,2)).astype(np.float32)
        self.vis = np.ones((8,2,720),dtype=bool)
        self.points = rng.normal(size=(720,3))*.01
        self.ix = rng.permutation(np.r_[np.arange(20), 720+np.arange(20)])
        self.B = rng.standard_normal((80,16))
        for j in range(8):
            self.vis.reshape(8,-1)[j,self.ix[j]] = False
        view, node = divmod(self.ix,720)
        p = self.points[node]
        d2 = ((p[:,None]-p[None])**2).sum(-1)
        spatial = np.exp(-d2/(2*.01**2))*(view[:,None]==view[None])
        self.C = .35**2*np.kron(.8*np.eye(40)+.2*spatial,np.eye(2))
        W = np.linalg.pinv(self.B)
        self.nominal = W@self.C@W.T

    def evaluate(self):
        return gram(self.y,self.vis,self.points,self.ix,self.B,self.nominal)

    def test_native_precision_and_nesting(self):
        G,audit = self.evaluate()
        self.assertEqual(G.dtype,np.float64)
        self.assertEqual(G.shape,(2,8,8))
        self.assertAlmostEqual(audit['common_fraction'],32/40)
        self.assertAlmostEqual(audit['min_own_fraction'],39/40)
        self.assertLess(audit['orthogonality_max_abs'],1e-10)
        self.assertLess(audit['nested_readout_max_abs'],1e-10)
        json.dumps(audit,allow_nan=False)
        keep = self.vis.reshape(8,-1)[:,self.ix].all(0).repeat(2)
        Y = self.y.reshape(8,-1,2)[:,self.ix].reshape(8,-1)[:,keep].astype(float)
        Y -= Y.mean(0)
        C = self.C[np.ix_(keep,keep)]
        W = np.linalg.pinv(self.B[keep])
        Z = Y@W.T
        np.testing.assert_allclose(G[0],Y@np.linalg.solve(C,Y.T),atol=1e-10,rtol=1e-12)
        np.testing.assert_allclose(G[1],Z@np.linalg.solve(W@C@W.T,Z.T),atol=1e-10,rtol=1e-12)
        np.testing.assert_allclose(G.sum(-1),0,atol=1e-10)
        self.assertGreaterEqual(np.linalg.eigvalsh(G[0]-G[1]).min(),-1e-10)

    def test_all_eight_records_share_the_mask(self):
        G,_ = self.evaluate()
        # Every record excludes a different point. Changing those points
        # on ALL records, even when individually visible, cannot affect G.
        self.y.reshape(8,-1,2)[:,self.ix[:8]] += 1000
        self.y = self.y.astype(float)
        self.y += self.y[0]
        np.testing.assert_allclose(self.evaluate()[0],G,rtol=1e-12,atol=1e-10)
        order = np.array([7,2,3,1,4,5,0,6])
        self.y, self.vis = self.y[order], self.vis[order]
        np.testing.assert_allclose(self.evaluate()[0], G[:,order][:,:,order],atol=1e-10)

    def test_identical_and_collinear_responses(self):
        self.y[:] = self.y[0]
        np.testing.assert_allclose(self.evaluate()[0],0,atol=1e-16)
        self.y = self.y.astype(float)*np.arange(8)[:,None,None,None]
        for matrix in self.evaluate()[0]:
            self.assertEqual(np.linalg.matrix_rank(matrix,tol=1e-8),1)

    def test_geometry_failures(self):
        with self.assertRaises(ValueError):
            gram(self.y[:7],self.vis[:7],self.points,self.ix,self.B,self.nominal)
        before = self.vis.copy()
        self.vis.reshape(8,-1)[0,self.ix[:10]] = False
        with self.assertRaisesRegex(ValueError,'visibility'):
            self.evaluate()
        self.vis = before
        self.nominal *= 1.05
        with self.assertRaisesRegex(ValueError,'nominal'):
            self.evaluate()
        self.B[:,1] = self.B[:,2]
        with self.assertRaisesRegex(ValueError,'rank'):
            self.evaluate()


if __name__=='__main__':
    unittest.main()
