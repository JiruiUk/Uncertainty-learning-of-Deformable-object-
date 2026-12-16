"""Regression and isolation tests on synthetic inputs only."""
from unittest import TestCase,main
from unittest.mock import patch
import numpy as np
from .. import hloop_route as h


class TestRoute(TestCase):
    def test_gram(self):
        g=np.random.default_rng(76)
        B=g.normal(size=(16,16))
        d=g.normal(size=(2,16,20))
        v=B@B.T
        op=h.projection(d,v)
        for a in range(2):
            z=np.linalg.solve(np.linalg.cholesky(v+np.eye(16)),d[a])
            _,s,u=np.linalg.svd(z,full_matrices=False)
            m=s[:12,None]*u[:12]
            np.testing.assert_allclose(m.T@m,op[a].T@op[a],atol=2e-5)

    def test_receiver(self):
        ids=np.array([8,237])
        def mock(plan,w,C,seed,observe,column,mode,path):
            j=(list(ids)).index((seed-h.SEED-100000)//20)
            assert plan==w
            if path is None:
                a=h.ci.D[10*(plan+j):10*(plan+j)+12]
                q={'choice':np.repeat(a[:,None],4,axis=1)}
            else:
                a=path
                q={}
            return dict(actions=a,readout=np.array([observe(int(i)) for i in a]),**q)
        with patch.object(h.cr,'infer',mock):
            ops=dict(O=0,N=2)
            z=h.play(ops,ops,None,ids,0,lambda j,a:1000*j+a)
        for arm in h.ARMS:
            np.testing.assert_array_equal(z[arm+'_readout'],z[arm+'_actions']+np.arange(2)[:,None]*1000)
        z['ONB_actions']=z['ONA_actions']
        with self.assertRaises(AssertionError):
            h.validate(z,ids)


if __name__=='__main__':
    main()
