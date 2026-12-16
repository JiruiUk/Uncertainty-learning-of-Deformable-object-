import unittest
import numpy as np
from research.nlpair import design as s


class Design(unittest.TestCase):
    def test_grid(self):
        x, a, info = s.make(np.zeros((24,216)))
        self.assertEqual(x.shape,(24,17,216))
        self.assertEqual(len(info),24)
        self.assertEqual(len({(r['width_z'],r['direction']) for r in info}),8)
        for i, row in enumerate(x):
            self.assertTrue(np.array_equal(row[-1], row[7]))
            for k in (1,6,11):
                np.testing.assert_allclose(row[k+4],row[k+1]+row[k+3])
                self.assertAlmostEqual(row[k].max(),np.log(2.))
                self.assertAlmostEqual(row[k+2].max(),np.log(18.))
        self.assertEqual(len(np.unique(a)),75)

    def test_perturbed(self):
        x,a,info=s.make(np.random.default_rng(10).normal(size=(24,216)))
        self.assertEqual(s.validate(x,a),info)
        x[3,4,0]+=.01
        with self.assertRaises(AssertionError):
            s.validate(x,a)


if __name__=='__main__':
    unittest.main()
