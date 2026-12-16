"""Schur algebra, limiting cases, planning isolation, and frozen-posterior checks."""
from types import SimpleNamespace
import inspect
import unittest
import numpy as np
import torch
from .. import blind_contact as b
from .. import blind_route as original
from .. import cigi as ci
from .. import cigi_route as stream


class TestGeometry(unittest.TestCase):
    def make(self):
        r=np.random.default_rng(1284)
        w=SimpleNamespace(H=r.normal(size=(150,16,6)),F=r.normal(size=(150,16,4)),
                          D=np.eye(16),R=np.tile(np.eye(16)*.2,(150,1,1)))
        return w,b.joint(w)

    def test_exact_conditional(self):
        w,C=self.make()
        pred=ci.Operators(w,C)
        paths=b.random_path(123)
        for t in (0,1,5,11):
            a=paths[t]
            P=paths[:t]
            idx=b.indices(P)
            now=b.indices([a])
            W=pred.candidates(P)[now[0]//16]
            J=lambda i: pred.H[i].T@np.linalg.solve(C[np.ix_(i,i)],pred.H[i])
            Jp=J(idx)
            total=J(np.r_[idx,now])
            np.testing.assert_allclose(Jp+W.T@W,total,rtol=1e-10,atol=1e-10)
            G=lambda m:np.linalg.slogdet(np.eye(len(m))+m)[1]/2
            q=np.linalg.inv(np.eye(6)+Jp)
            np.testing.assert_allclose(G(total)-G(Jp),G(W@q@W.T),atol=1e-10)
            h,_,S=b.innovation(C,paths[:t+1],w.H[paths[:t+1]],np.zeros((t+1,16)))
            np.testing.assert_allclose(np.linalg.solve(np.linalg.cholesky(S),h),W,atol=1e-11)
            np.testing.assert_allclose(pred.candidates(P[::-1]),pred.candidates(P),atol=1e-11)

    def test_zero_cross(self):
        w,C=self.make()
        A=ci.Operators(w,C)
        from scipy.linalg import block_diag
        pred=ci.Operators(w,block_diag(*A.diag))
        np.testing.assert_array_equal(pred.candidates([]),A.base)
        np.testing.assert_array_equal(pred.candidates(b.random_path(0)),pred.base)

    def test_duplicate_limit(self):
        J=[]
        for r in (.1,.001,1e-7):
            H=np.tile(np.eye(16),(2,1))
            C=np.kron(np.ones((2,2)),np.eye(16))+np.eye(32)*r
            diag=np.tile((1+r)*np.eye(16),(2,1,1))
            W=ci.whiten(H,C,np.arange(16,32)[None],np.arange(16),diag)[0]
            I=np.linalg.slogdet(np.eye(16)+W@W.T*(1+r)/(2+r))[1]/2
            np.testing.assert_allclose(I,8*np.log(1+r/(2+r)**2),atol=1e-10)
            J.append(I)
        assert J[0]>J[1]>J[2] and J[-1]<3e-7

    def test_controller(self):
        self.assertEqual(list(inspect.signature(stream.infer).parameters),
                         ['scorer','w','C','seed','observe','column','mode','path'])
        for i in range(ci.N):
            self.assertEqual(len(set(ci.ctrl(ci.SEED,i))&set(ci.D)),12)

if __name__=='__main__':
    unittest.main()
