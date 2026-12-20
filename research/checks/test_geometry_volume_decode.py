"""Synthetic and analytic checks of the opt-in volume readout diagnostic."""
import unittest
import numpy as np
from scipy.special import ndtr
from research.geometry import volume_decode as v


class DecoderTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(14)
        self.x=rng.normal(size=(28,16))
        self.y=rng.normal(size=(28,3))
        self.tr=np.arange(20)
        self.te=np.arange(20,28)

    def test_ridge_matches_primal_equations_and_whitened_noise(self):
        for param in [None,12]:
            m,var,df=v.fit(self.x@self.x.T,self.tr,self.te,self.y.T,param)
            z=self.x[:20]-self.x[:20].mean(0)
            gram=z.T@z
            if param is None:
                reg=20.
            else:
                from scipy.optimize import brentq
                reg=brentq(lambda a:np.trace(np.linalg.solve(gram+a*np.eye(16),gram))-12.,1.e-5,1000)
                self.assertAlmostEqual(df,12,places=7)
            beta=np.linalg.solve(gram+reg*np.eye(16),z.T@self.y[:20])
            expected=(self.x[20:]-self.x[:20].mean(0))@beta+self.y[:20].mean(0)
            np.testing.assert_allclose(m,expected.T,atol=1e-10)
            np.testing.assert_allclose(var,(beta**2).sum(0),atol=1e-10)

    def test_no_test_label_use_and_shift_invariance(self):
        trial=self.x+5
        a,b,_=v.fit(trial@trial.T,self.tr,self.te,self.y.T)
        self.y[self.te]=333.
        c,d,_=v.fit(self.x@self.x.T,self.tr,self.te,self.y.T)
        np.testing.assert_allclose(a,c,atol=1e-10)
        np.testing.assert_allclose(b,d,atol=1e-10)

    def test_balanced_metrics(self):
        y=np.array([1,1,5,5,5,9,9,9])
        m=np.vstack([y,y,np.ones(8)*5])
        var=np.broadcast_to(np.array([0.,2.,0.])[:,None],(3,8))
        stats=v.cell(m,var,y)
        np.testing.assert_allclose(stats['order'],[1,(2*ndtr(2)+ndtr(4))/3,.5])
        np.testing.assert_allclose(stats['order15'],[1,ndtr(2),.5])
        np.testing.assert_allclose(stats['rmse'],[0.,2.,32/3])
        np.testing.assert_allclose(stats['clean_order'],[1.,1.,.5])

    def test_unbiased_energy(self):
        y=np.array([1,1,5,5,5,9,9,9])
        x=np.array([0,2,5,5,5,9,9,9])
        self.assertAlmostEqual(v.energy(np.outer(x,x),y),63.)
        self.assertAlmostEqual(v.energy(np.eye(8),y),0.)
        self.assertAlmostEqual(v.energy(np.outer(x+4,x+4),y),63.)

    def test_permutations(self):
        groups=np.arange(24).reshape(3,8)
        y=np.arange(24)
        ix,lab=v.shuffle(groups,y,200,42)
        np.testing.assert_array_equal(lab[0],y)
        for g in groups:
            np.testing.assert_array_equal(np.sort(lab[:,g]),np.tile(g,(201,1)))
        np.testing.assert_array_equal(np.take_along_axis(lab,ix,axis=1),np.tile(y,(201,1)))

    def test_holm(self):
        np.testing.assert_allclose(v.holm([.04,.01,.09,.02]),[.08,.04,.09,.06])

    def test_tables_and_retraining(self):
        from itertools import product
        from unittest.mock import patch
        from research.geometry import volume_score as scorer
        grid=np.array(list(product(range(3),range(4),range(3),range(4))))
        factors=np.repeat(grid,np.where(grid.sum(1)%3==0,2,3),axis=0)
        rng=np.random.default_rng(24)
        z=rng.normal(size=(384,18))
        z[:,0]+=9*factors[:,0]
        rest=rng.normal(size=z.shape)
        g=z@z.T
        r=rest@rest.T
        grams=np.stack([g+r,g,r,r])[:,None]*np.array([1,3,6,12])[None,:,None,None]
        with patch.object(scorer,'DRAWS',50),patch.object(scorer,'PERMS',25):
            tables,null=scorer.calculate(factors,grams)
        self.assertEqual(null.shape,(4,26))
        self.assertGreater(null[1,0],.98)
        self.assertLess(abs(null[1,1:].mean()-.5),.08)
        self.assertTrue(np.allclose(null[2],null[3]))
        for row in tables['paired']:
            if row['contrast']=='complement-random16':
                self.assertEqual(row['mean'],0.)

    def test_equal_representations_across_folds(self):
        import itertools
        grid=np.array(list(itertools.product(range(3),range(4),range(3),range(4))))
        factors=np.repeat(grid,np.where(grid.sum(1)%3==0,2,3),axis=0)
        rng=np.random.default_rng(21)
        x=rng.normal(size=(len(factors),17))
        x[:,0]+=4*factors[:,0]
        g=x@x.T
        d=v.Layout(factors)
        for method in ['ridge','df12','within_depth']:
            m,var,df=v.crossfit(g,d,d.y[None,:],method)
            self.assertEqual(m.shape,(1,384))
            self.assertTrue((var>=0).all())
            self.assertTrue(np.allclose(df,12) if method=='df12' else len(df)>0)
            self.assertTrue(np.all(v.cell(m[:,d.groups[0]],var[:,d.groups[0]],d.y[d.groups[0]])['order']>.5))
