import unittest
from types import SimpleNamespace as NS
import numpy as np
from scipy.special import ndtr
from scipy.stats import multivariate_normal as mvn
from research.geometry.size_analysis import canonical, signal, lda_metrics, forward_templates, score_samples, nuisance
from research.geometry.size_summary import resampling, table


class AnalysisTests(unittest.TestCase):
    def test_summary_pairs(self):
        depth = np.repeat([0,10,20],24)
        r = resampling(depth,200)
        np.testing.assert_array_equal(r.reshape(len(r),3,24).sum(2),24)
        v = NS(depth=depth,fold=np.tile(np.arange(6),12))
        for k in ['z','dense','frozen','center_H','secant','quadratic']:
            setattr(v,k+'_acc',np.ones((72,2,4))*.7)
        for k in ['z','dense']:
            setattr(v,k+'_auc',np.ones((72,72,4))*.73)
            for m in ['d','c']:
                for p in ['','_raw','_floor']:
                    setattr(v,k+'_'+m+p,np.ones((72,4)))
        for k in ['h_energy','along','retained','mismatch']:
            setattr(v,k,np.ones((72,4)))
        values = table(v,draws=50)
        for item in values:
            if item['metric']=='dense_minus_z':
                self.assertEqual(item['hi'],0.)
            if item['metric']=='z_auc':
                self.assertAlmostEqual(item['lo'],.73)

    def test_midpoint_and_repeat_subtraction(self):
        rng = np.random.default_rng(702)
        slot = np.array([[4,0,5,3,1,2],[0,1,2,3,4,5]])
        x = rng.normal(size=(2,6,4))
        x[:,2] = x[:,:2].mean(1)
        x[:,3:] = x[:,:3]
        H = rng.normal(size=(12,3,4))
        raw = x[np.arange(2)[:,None],np.argsort(slot)]
        panel = NS(x=raw,slot_order=slot)
        z = np.einsum('teb,grb->gtre', H,raw)
        np.testing.assert_allclose(canonical(z,slot),np.einsum('teb,grb->gtre',H,x))
        def check(z):
            return signal(panel,NS(coeff=z, R=np.tile(np.eye(3),(2,12,1,1)),
                                    gram=z@z.swapaxes(-1,-2)),H)
        o = check(z)
        for a in ['z','dense']:
            for key in ['_c','_d_floor']:
                np.testing.assert_allclose(o[a+key],0.,atol=1e-9)
            for key in ['h_energy','along','retained','z_d']:
                np.testing.assert_allclose(o[a+'_d'],o[key])
        np.testing.assert_allclose(o['mismatch'],0.,atol=1e-9)
        z[0,:,slot[0,2]] += 3
        z[0,:,slot[0,5]] -= 1
        v = check(z)
        self.assertAlmostEqual(v['dense_c'][0,-1],-3*12*3)
        self.assertAlmostEqual(v['z_c_floor'][0,-1],.5*4**2*3*12)
        np.testing.assert_allclose(v['z_c'],v['dense_c'],atol=1e-9)

    def test_ranking(self):
        m = np.zeros((2,2,2,4))
        acc,auc = lda_metrics(m,m)
        np.testing.assert_array_equal(acc,.5)
        np.testing.assert_array_equal(auc,.5)
        m[:,0]=2
        m[:,1]=-2
        acc,auc = lda_metrics(m,np.ones_like(m))
        np.testing.assert_allclose(acc,ndtr(2))
        np.testing.assert_allclose(auc,ndtr(4/np.sqrt(2)))
        reverse = lda_metrics(-m,np.ones_like(m))
        np.testing.assert_allclose(acc+reverse[0],1)
        np.testing.assert_allclose(auc+reverse[1],1)

    def test_forward(self):
        rng = np.random.default_rng(9)
        h = rng.normal(size=(4,3))
        inc = rng.normal(size=(3,2,4))
        mu = rng.normal(size=4)
        base = mu+inc
        tr = np.concatenate([base,base.mean(1,keepdims=True)],axis=1)[:,:,None,:]
        template = forward_templates(tr,np.arange(3)*10,mu,inc)
        for v in template:
            np.testing.assert_allclose(v,base)
        tr[:,2] += 1
        t = forward_templates(tr,np.arange(3)*10,mu,inc)
        np.testing.assert_allclose(t[2],base+1)
        np.testing.assert_allclose(t[3],base)
        y = rng.normal(size=(10,4))
        p = NS(precision=np.stack([np.eye(3),2*np.eye(3)]),jp=[.6,.4])
        mix = nuisance(h,np.eye(4),p)
        fitted = score_samples(y,t,mix)
        np.testing.assert_allclose(fitted,-score_samples(y,t[:,:,::-1],mix),atol=1e-9)
        a,b = [sum(pi*mvn.pdf(y,mean=mean,cov=np.eye(4)+h@np.linalg.inv(P)@h.T)
                   for pi,P in zip(p.jp,p.precision) for mean in base[:,k]) for k in range(2)]
        np.testing.assert_allclose(fitted[0],np.log(a/b),atol=1e-9)


if __name__ == '__main__':
    unittest.main()
