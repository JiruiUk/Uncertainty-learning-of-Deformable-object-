"""Synthetic checks for the archived force/displacement probe."""
import unittest
import numpy as np
from research.elasticity import joint as e


class Components(unittest.TestCase):
    def test_split(self):
        pairs = np.random.default_rng(1).permutation(64).reshape(-1,2)
        done = []
        for t,parts in e.partition(pairs):
            done.extend(t)
            np.testing.assert_array_equal(np.sort(np.r_[t,np.concatenate(parts)]),np.arange(64))
            for group in [t,*parts]:
                assert np.isin(pairs,group).sum(1).tolist().count(1)==0
        self.assertEqual(sorted(done),list(range(64)))

    def test_linear(self):
        rng = np.random.default_rng(23)
        x = rng.normal(size=(28,5))
        y = rng.normal(size=(28,9))
        tr = np.arange(20)
        te = np.arange(20,28)
        centered = x-x[tr].mean(0)
        centered /= np.sqrt(np.square(centered[tr]).sum()/len(tr))
        k = e.kernel(e.normalized(x@x.T,tr),tr,0)
        np.testing.assert_allclose(k,centered@centered.T,atol=1e-12)
        L = e.grid_pred(k,tr,te,y)
        for r,alpha in enumerate(e.GRID):
            a = centered[tr]
            w = np.linalg.solve(a.T@a+alpha*np.eye(5),a.T@(y[tr]-y[tr].mean(0)))
            np.testing.assert_allclose(L[r],centered[te]@w+y[tr].mean(0),atol=1e-9)
        self.assertEqual(e.ap(np.zeros(4),np.array([0,0,1,0])),.25)

    def test_holdout(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(32,5))
        y = e.targets(rng.normal(size=(32,9)))
        pairs=np.arange(32).reshape(-1,2)
        hold,_=next(e.partition(pairs))
        def run():
            return e.fit_one((12,'Z',{'Z':x@x.T},pairs,y))[2]
        first=run()
        y[hold] *= -20
        second=run()
        np.testing.assert_allclose(first[hold],second[hold],atol=1e-12)

    def test_completion(self):
        rng = np.random.default_rng(8)
        n = 9
        b = rng.normal(size=(40,16))
        vis = np.ones((n,20),bool)
        vis[0,:4] = False
        d = rng.normal(size=(n,40))
        c = np.stack([np.linalg.lstsq(b[h],v[h],rcond=None)[0] for h,v in zip(vis.repeat(2,1),d)])
        z = c+rng.normal(size=c.shape)*.05
        out,report = e.data_blocks(dict(ix0=np.arange(20),points=rng.normal(size=(20,3)),x=d,
                                      d0=d.reshape(n,20,2),v0=vis,b0=b,clean=c[:,None],Z=z[:,None],
                                      R=np.eye(16)[None]),0)
        self.assertLess(report['noisy'],1e-12)
        np.testing.assert_allclose(out['D']@np.linalg.pinv(b).T,z,atol=1e-12)
        np.testing.assert_allclose(out['U']@b,0.,atol=1e-12)

    def test_scoring(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(32,5))
        m=np.zeros_like(x,dtype=bool)
        m[:28,1]=True
        y=e.targets(x)
        y[:,0]+=2
        v=e.metrics(x,m,y)
        np.testing.assert_allclose(v['scale'],4)
        np.testing.assert_allclose(v['spatial'],0)
        a,c=e.score({(12,'D'):y,(12,'Z'):e.targets(x)},x,m,np.arange(32).reshape(-1,2))
        self.assertAlmostEqual(next(r['mean'] for r in c if r['metric']=='scale'),2)
        self.assertAlmostEqual(next(r['low'] for r in c if r['metric']=='scale'),2)


if __name__=='__main__':
    unittest.main()
