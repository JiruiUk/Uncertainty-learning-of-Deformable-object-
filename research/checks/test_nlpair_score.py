import unittest
import numpy as np
from research.nlpair import design as ds
from research.nlpair import score as st


class System(unittest.TestCase):
    def test_matched(self):
        rng=np.random.default_rng(2026)
        x,a,_=ds.make(np.zeros((24,216)))
        H=rng.normal(size=(150,16,216))*.015
        mu=rng.normal(size=(150,16))
        C=np.eye(1200)
        B=np.stack([np.eye(216)*.1]*3)
        prior=np.array([.4,.4,.2])
        readings=mu[a[0],None,:]+x[0]@H[a[0]].transpose(0,2,1)
        diff=readings-readings[:,:1]
        values=dict(coeff=readings,own=readings,R=np.stack([np.eye(16)]*12),
                    gram=diff@diff.transpose(0,2,1))
        out=st.panel(0,12,x[0],a[0],values,(mu,dict(N=H),C,B,prior))
        self.assertAlmostEqual(out['contrast']['10']['unit_ratio'],1.)
        self.assertAlmostEqual(out['contrast']['20']['interaction'],0.)
        self.assertAlmostEqual(out['depth']['10-0']['alpha6'],0.)
        self.assertAlmostEqual(out['spatial']['AB10']['known_acc'],out['spatial']['AB10']['full_acc'])
        self.assertTrue(0<out['face']['side10']['strength'])
        self.assertEqual(len(out['spatial']),24)
        result,vectors,rows=st.aggregate([out]*24,12)
        self.assertGreater(len(rows),290)
        self.assertAlmostEqual(result['depth']['10-0']['alpha6']['mean'],0.)
        self.assertEqual(st.verdict(result)['interaction'],False)


if __name__=='__main__':
    unittest.main()
