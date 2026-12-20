"""Synthetic checks without access to the stored observations."""
import unittest

import numpy as np

from research.sensing import forecast as a


class ScoreTest(unittest.TestCase):
    def test_groups(self):
        p = np.array([[.6, .6, .2], [.5, .5, .5], [.4, .8, .1]])
        z = np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]], dtype=bool)
        np.testing.assert_allclose(a.ap(p, z), [(.5 + 2/3) / 2, np.nan, (.5 + 2/3) / 2])

    def test_boundaries(self):
        v = np.array([-.03, -.02, -.001, 0., .0001, .02, .03])
        np.testing.assert_array_equal(a.bins(v), [0, 1, 1, 2, 3, 3, 4])

    def test_whole_pairs_and_ties(self):
        x = np.array([-.03, .01, 0., 1., -.02])
        y = np.array([-.06, .02, 0., 2., -.04])
        pairs = np.array([0, 1, 0, 1, 0])
        samples = np.array([[2, 0], [0, 2], [1, 1]])
        s = a.summarize(x, y, pairs, samples)
        self.assertAlmostEqual(s['slope']['estimate'], 2)
        self.assertAlmostEqual(s['bias']['estimate'], x.mean())
        self.assertAlmostEqual(s['agreement']['estimate'], .9)
        self.assertAlmostEqual(s['ordering']['estimate'], np.abs(y).mean())
        self.assertAlmostEqual(s['y']['lower'], np.percentile([y[pairs == 0].mean(), y[pairs == 1].mean(), y.mean()], 2.5))
        self.assertEqual(s['slope']['defined'], 3)

    def test_empty_group(self):
        w = np.array([[2, 0], [0, 2], [1, 1]])
        out = a.summarize(np.array([0.]), np.array([1.]), np.array([1]), w)
        self.assertEqual(out['x']['defined'], 2)
        self.assertIsNone(out['slope']['estimate'])
        self.assertEqual(out['slope']['defined'], 0)
        self.assertEqual(out['agreement']['estimate'], .5)


if __name__ == '__main__':
    unittest.main()
