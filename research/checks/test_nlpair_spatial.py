"""Synthetic camera and spatial contrasts. No sealed data or posterior replay."""
import unittest
import numpy as np
from scipy.special import logsumexp, ndtr
from research.nlpair.spatial import one


def case(n=16, p=23, seed=14400001):
    rng = np.random.default_rng(seed)
    def pd(k):
        x = rng.normal(size=(k, k))
        return np.eye(k)*.25 + x@x.T/k
    R = pd(n)
    C = R + .6*pd(n)
    B = np.array([.12*pd(p), .8*pd(p), 3.*pd(p)])
    pi = np.array([.21, .53, .26])
    H = rng.normal(size=(n, p))/np.sqrt(p)
    mu = rng.normal(size=n)
    b = rng.normal(size=p)
    m1, m0 = np.zeros((2, p))
    m1[:3] = 1.2
    m0[2:5] = 1.2
    y1 = mu + H@(b+m1) + .45*rng.normal(size=n)
    y0 = mu + H@(b+m0) + .35*rng.normal(size=n)
    noise = np.linalg.cholesky(R) @ rng.normal(size=(n, 256))
    full_sq = 1.3*(y1-y0) @ np.linalg.solve(R, y1-y0)
    return y1, y0, m1, m0, b, H, mu, C, R, B, pi, full_sq, np.c_[noise, -noise]


class SpatialTest(unittest.TestCase):
    def test_direct_reference(self):
        args = case()
        y1, y0, m1, m0, b, H, mu, C, R, B, pi, sq, noise = args
        out = one(*args)
        self.assertTrue(all(type(x) is float and np.isfinite(x) for x in out.values()))
        d = y1-y0
        q = H @ (m1-m0)
        s = np.sqrt(d @ np.linalg.inv(R) @ d)
        self.assertAlmostEqual(out['ols_d'], s)
        self.assertAlmostEqual(out['ols_ret'], s*s/sq)
        self.assertAlmostEqual(out['full_acc'], ndtr(np.sqrt(sq)/2))
        for part, S in [('hr', R), ('hc', C)]:
            a = np.linalg.inv(S) @ q
            a /= np.sqrt(a @ R @ a)
            gap = a @ d
            self.assertAlmostEqual(out[part+'_d'], gap)
            self.assertAlmostEqual(out[part+'_acc'], ndtr(gap/2))
            self.assertAlmostEqual(out[part+'_ret'], max(gap, 0.)**2/sq)
            self.assertAlmostEqual(out[part+'_ols_ret'], max(gap, 0.)**2/(s*s))
        center = mu + H @ (b+(m1+m0)/2)
        self.assertAlmostEqual(out['known_acc'], (ndtr(a@(y1-center))+ndtr(a@(center-y0)))/2)
        self.assertAlmostEqual(out['mid_shift'], a @ ((y1+y0)/2-center))

        # Compare two independently evaluated density mixtures to the fast
        # common-noise implementation, without sharing any whitening steps.
        M = C + H @ B @ H.T
        A = np.linalg.inv(M)
        bias = np.log(pi)-.5*np.linalg.slogdet(M)[1]
        def score(y, m):
            r = y - mu - H@m
            return logsumexp(bias-.5*(r @ A @ r))
        for true, mean in enumerate((y0, y1)):
            votes = []
            for e in noise.T:
                margin = score(mean+e, m1)-score(mean+e, m0)
                votes.append(.5 if margin == 0 else float((margin>0) == true))
            self.assertAlmostEqual(out[f'unknown_{true}'], np.mean(votes))
        self.assertAlmostEqual(out['unknown_acc'], .5*(out['unknown_0']+out['unknown_1']))
        self.assertAlmostEqual(out['loss_total'], sum(out['loss_'+k] for k in ('ols','hr','hc','mid','bg')))

    def test_direction_and_ties(self):
        y1, y0, m1, m0, b, H, mu, C, R, B, pi, sq, noise = case()
        a, z = mu + H@(m1+b), mu + H@(m0+b)
        full = (a-z)@np.linalg.solve(R,a-z)
        rest = (b,H,mu,R,R,B,pi,full,noise)
        good = one(a,z,m1,m0,*rest)
        for k in ('ols_ret','hr_ret','hc_ret'):
            self.assertAlmostEqual(good[k], 1.)
        self.assertAlmostEqual(good['known_acc'], good['full_acc'])
        bad = one(z,a,m1,m0,*rest)
        for part in ('hr','hc'):
            self.assertLess(bad[part+'_d'], 0.)
            self.assertEqual(bad[part+'_ret'], 0.)
            self.assertLess(bad[part+'_acc'], .5)
        tie = one(a,z,m0,m0,*rest)
        self.assertEqual(tie['q_zero'], 1.)
        for k in ('hr_acc','hc_acc','known_acc','unknown_acc','unknown_1','unknown_0'):
            self.assertEqual(tie[k], .5)

    def test_swapping_and_camera_coordinates(self):
        args = case()
        y1, y0, m1, m0, b, H, mu, C, R, B, pi, sq, noise = args
        left = one(*args)
        right = one(y0,y1,m0,m1,*args[4:])
        A = np.eye(len(y0))+.04*np.random.default_rng(987).normal(size=C.shape)
        transformed = one(A@y1,A@y0,m1,m0,b,A@H,A@mu,A@C@A.T,A@R@A.T,B,pi,sq,A@noise)
        for key in left:
            self.assertAlmostEqual(left[key], transformed[key], msg=key)
            swap = {'unknown_1':'unknown_0','unknown_0':'unknown_1'}.get(key, key)
            self.assertAlmostEqual(left[key], (-1 if key=='mid_shift' else 1)*right[swap], msg=key)


if __name__=='__main__':
    unittest.main()
