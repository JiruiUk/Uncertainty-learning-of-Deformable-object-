import unittest
import numpy as np
from research.geometry import col_design as a


class TestFields(unittest.TestCase):
    def test_design(self):
        z=a.design(np.eye(216)[None].repeat(3,0),np.ones(3)/3)
        for i in range(32):
            fields=z['x'][i,z['slots'][i]]
            np.testing.assert_array_equal(fields[:4],fields[4:])
            mask=fields-z['b'][i]
            np.testing.assert_array_equal((mask>0).sum(1),[5,9,5,9]*2)
            np.testing.assert_allclose(mask.max(1),np.log([2,2,4,4]*2))
            self.assertEqual(len(np.unique(fields,axis=0)),4)
            centers=[np.argwhere(m.reshape(6,6,6)>0).mean(0) for m in mask]
            np.testing.assert_array_equal(centers,np.tile(centers[0],(8,1)))
        self.assertEqual(np.unique(z['b'],axis=0).shape[0],32)

    def test_invalid(self):
        z=a.design(np.eye(216)[None].repeat(3,0),np.ones(3)/3)
        z['x'][1,1,2]+=1
        with self.assertRaises(AssertionError):
            a.validate(**z)
