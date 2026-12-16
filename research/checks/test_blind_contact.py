"""Synthetic tests for a fixed-budget, truth-free experiment."""
import unittest
import numpy as np
from types import SimpleNamespace
from .. import blind_contact as b


def fake():
    r=np.random.default_rng(29)
    B=r.normal(size=(16,16))
    return SimpleNamespace(H=r.normal(size=(150,16,5)),F=r.normal(size=(150,16,4)),
        D=B@B.T+np.eye(16),R=np.repeat(np.eye(16)[None],150,axis=0))


class Blind(unittest.TestCase):
    def test_kernel(self):
        r=np.random.default_rng(867)
        w=fake()
        data=[(b.DEEP,r.normal(size=(75,16))) for _ in range(22)]
        data.append((b.DEEP[:3],np.ones((3,16))))
        K,n=b.estimate_kernel(w,data)
        self.assertEqual(n.min(),22)
        self.assertEqual(n.max(),23)
        old=b.joint(w)
        new=b.joint(w,K,.98)
        np.linalg.cholesky(new)
        self.assertGreater(np.linalg.norm(old-new),1.)
        for ids in np.split(b.indices(b.DEEP),75):
            np.testing.assert_array_equal(old[np.ix_(ids,ids)],new[np.ix_(ids,ids)])
        np.testing.assert_array_equal(b.indices(b.DEEP),np.arange(1200))
        for a in [-1,2,151]:
            with self.assertRaises(AssertionError):
                b.indices([a])

    def test_prefix(self):
        w=fake()
        acts=b.random_path(143)
        C=b.joint(w)
        yy=np.random.default_rng(31).normal(size=(12,16))
        A,y=0,0
        for k in range(1,13):
            a=acts[:k]
            H=w.H[a]
            G,d=b.increment(*b.innovation(C,a,H,yy[:k]))
            A=A+G
            y=y+d
            q=b.indices(a)
            M=H.reshape(len(q),-1)
            p=M.T@np.linalg.inv(C[np.ix_(q,q)])
            np.testing.assert_allclose(A,p@M,atol=1e-10)
            np.testing.assert_allclose(y,p@yy[:k].ravel(),atol=1e-10)
        old=b.validate(w,[acts],[yy],None,0)[0]
        for k in range(7,13):
            _,v,R=b.innovation(b.joint(w,sensor=False),acts[:k],w.H[acts[:k]],yy[:k])
            np.testing.assert_allclose(b.scores(v,R),old[k-7],atol=1e-10)

    def test_control(self):
        for i in range(b.N):
            a=b.random_path(i)
            self.assertEqual(len(set(a)&set(b.DEEP)),12)
            np.testing.assert_array_equal(a,b.random_path(i))


if __name__=='__main__':
    unittest.main()
