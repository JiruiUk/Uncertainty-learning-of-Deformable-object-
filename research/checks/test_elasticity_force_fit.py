"""Synthetic invariants for the scale-conditioned force probe."""
import unittest
import numpy as np

from research.elasticity import force_fit as f


class Checks(unittest.TestCase):
    def test_geometry_and_contrast(self):
        x=np.zeros((2,216))
        m=x.astype(bool)
        m[1,[0,1]]=True
        x[1,:2]=[1.,3.]
        y=f.labels(x,m)
        np.testing.assert_array_equal(y['position'][1],[-25,-25,10])
        self.assertEqual(y['size'][1,0],2)
        self.assertEqual(y['contrast'][1,0],2.)
        self.assertTrue(np.isnan(y['position'][0]).all())
        self.assertEqual(y['presence'][0,0],0.)

    def test_residualization(self):
        s=np.linspace(-2,2,40)[:,None]
        y=np.column_stack((s**3+2*s,s**2))
        for rich in (False,True):
            trend=f.project(s,y,29,rich)
            np.testing.assert_allclose(trend,y,atol=1e-10)
            y[29:]+=500
            np.testing.assert_allclose(f.project(s,y,29,rich),trend,atol=1e-10)
            y[29:]-=500

    def test_shuffle(self):
        s=np.random.default_rng(31).normal(size=(60,1))
        g=f.derange(s,37)
        np.testing.assert_array_equal(np.sort(g[:37]),np.arange(37))
        np.testing.assert_array_equal(np.sort(g[37:]),np.arange(37,60))
        self.assertTrue(np.all(g!=np.arange(len(g))))

    @staticmethod
    def toy():
        rng=np.random.default_rng(40)
        n=56
        d={k:rng.normal(size=(n,12,l)) for k,l in [('P',1),('Z',16),('F',3)]}
        d['s']=rng.normal(size=(n,1))
        y={'position':d['F'][:,0].copy(),'size':rng.normal(size=(n,1)),
           'contrast':rng.normal(size=(n,1))}
        return d,y

    def test_future_and_truth_dont_affect_predictions(self):
        d,y=self.toy()
        groups=np.arange(48).reshape(4,12)
        hold=np.arange(48,56)
        def pred():
            return f.outer(d,y,groups,hold,1,'SZP',('position',),False)[0]
        before=pred()
        for k in ['F','Z','P']:
            d[k][:,1:]+=20
        y['position'][hold]+=500
        after=pred()
        for k in before:
            np.testing.assert_array_equal(before[k],after[k])
        self.assertLess(np.square(before['position','force']-d['F'][hold,0]).mean(),
                        np.square(before['position','base']-d['F'][hold,0]).mean())

    def test_no_scale_oracle_in_zp(self):
        d,y=self.toy()
        def pred():
            return f.outer(d,y,np.arange(48).reshape(4,12),np.arange(48,56),3,'ZP',('size',),False)[0]
        a=pred()
        d['s']*=0
        b=pred()
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])

    def test_copying_label_respects_controls(self):
        d,y=self.toy()
        hold=np.arange(48,56)
        def pred():
            return f.outer(d,y,np.arange(48).reshape(4,12),hold,12,'Sother',('contrast',),False)[0]
        a=pred()
        y['contrast'][hold]=1e6
        b=pred()
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])


if __name__=='__main__':
    unittest.main()
