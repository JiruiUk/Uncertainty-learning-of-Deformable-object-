import unittest
import numpy as np
from ..h_replay_fit import local


class HTest(unittest.TestCase):
    def test_identify(self):
        g=np.random.default_rng(123)
        x=g.normal(size=(400,15))
        h=g.normal(size=(4,15))
        h-=h.mean(1,keepdims=True)
        y=x@h.T+5*x.mean(1,keepdims=True)+3
        fit,shrunk=local(x,y,[1e-10,1.])
        np.testing.assert_allclose(fit,h,atol=1e-8)
        np.testing.assert_allclose(fit.sum(1),0,atol=1e-12)
        self.assertLess(np.linalg.norm(shrunk),np.linalg.norm(fit))

    def test_nuisance(self):
        g=np.random.default_rng(121)
        x=g.normal(size=(80,216))
        y=g.normal(size=(80,16))
        r=local(x,y,[.03,.1])
        other=local(x,y+2-6*x.mean(1,keepdims=True),[.03,.1])
        np.testing.assert_allclose(other,r,atol=1e-12)
        np.testing.assert_allclose(r.sum(2),0,atol=1e-12)


if __name__=='__main__':
    unittest.main()
