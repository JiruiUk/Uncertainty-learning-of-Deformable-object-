"""Streaming and pairing invariants on synthetic data only."""
import unittest
from unittest.mock import patch
import numpy as np
from research.sensing import route as s


class Route(unittest.TestCase):
    def fake(self,planner,w,C,seed,observe,column,mode=None,path=None):
        i=(seed-self.seed-100000)//20
        self.assertEqual(mode,'S0' if path is None else None)
        out={}
        if path is None:
            path=s.ci.D[i:i+12]
            out['choice']=np.repeat(path[:,None],4,axis=1)
        return dict(actions=path,raw=np.asarray([observe(a) for a in path]),**out)

    def setUp(self):
        self.ids=np.array([1,23])
        self.seed=14530101
        self.fixed=s.ci.D[20:32].tolist()
        self.other=s.ci.D[-12:].tolist()

    def play(self,dev=False):
        with patch.object(s.cr,'infer',self.fake):
            return s.play(None,None,None,self.ids,13,lambda j,a:1000*j+a,self.seed,self.fixed,
                          self.other if dev else None)

    def test_receivers(self):
        d=self.play()
        for arm in 'ABRS':
            np.testing.assert_array_equal(d[arm+'_raw'],d[arm+'_actions']+1000*np.arange(2)[:,None])
        np.testing.assert_array_equal(d['S_actions'],[self.fixed]*2)
        np.testing.assert_array_equal(d['B_actions'],d['A_actions'][::-1])
        d['B_actions']=d['A_actions']
        with self.assertRaises(AssertionError):
            s.validate(d,self.ids,self.fixed,self.seed)

    def test_isolation(self):
        d=self.play(True)
        self.assertNotIn('B_actions',d)
        self.assertNotIn('R_actions',d)
        np.testing.assert_array_equal(d['P_actions'],[self.other]*2)
        d['P_actions']=d['S_actions']
        with self.assertRaises(AssertionError):
            s.validate_dev(d,self.ids,self.fixed,self.other,self.seed)

    def test_frozen(self):
        d=self.play()
        for arm in 'ASR':
            fail=dict(d)
            fail[arm+'_actions']=np.array(d[arm+'_actions'])
            fail[arm+'_actions'][0,0]=0
            with self.assertRaises(AssertionError):
                s.validate(fail,self.ids,self.fixed,self.seed)


if __name__=='__main__':
    unittest.main()
