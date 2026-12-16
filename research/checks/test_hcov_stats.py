"""Synthetic-only tests of the locked H by covariance analysis."""
import json
import unittest
import numpy as np

from .. import hcov_stats as hs


def example():
    # Vary partner composition and block volume, including objects missing each region.
    rng = np.random.default_rng(1842)
    n = 48
    x = rng.normal(size=(n, 216))
    mask = np.zeros_like(x, dtype=bool)
    inner = np.arange(216).reshape(6, 6, 6)[1:-1, 1:-1, 1:-1].ravel()
    for i in range(n):
        if i % 4 in (0, 1, 3):
            mask[i, inner[:1+i % 7]] = True
            mask[i, :3] = True
    mask[2:4] = False
    mask[0, :3] = False
    mask[1, inner] = False
    threshold = {tag: {str(t): {'threshold': c} for t in [6, 12]}
                 for tag, c in [('target_ig', .75), ('random', .25)]}
    p = rng.uniform(0, .08, size=(n, 6, 5, 12, 216))
    # Only R12 should satisfy the primary claims. Keep ties, exact endpoints and cuts.
    p[:, :, :, 5] = .25
    p[:, 0, 0, 11] = mask * .75
    p[:, 1, 0, 11] = mask * .4
    p[:, 2, 0, 11] = mask * .2
    p[:, 3, 0, 11] = mask
    p[:, 4, 0, 11] = 0.
    p[:, 5, 0, 11] = mask * .5
    mean = np.broadcast_to(x[:, None, None, None, :]+.3, (n, 6, 5, 2, 216))
    bounds = np.broadcast_to(mean[..., None, None, :], (n, 6, 5, 2, 2, 2, 216)).copy()
    bounds[..., 0, 0, :] -= 1.
    return x, mask, dict(prob=p, mean=mean, bounds=bounds), threshold


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = example()
        cls.result, cls.v, cls.rel = hs.analyze(*cls.data)

    def test_cells_and_decision(self):
        x, mask, arrays, cuts = self.data
        self.assertEqual(self.result['truth']['n_fully_internal'], 1)
        self.assertAlmostEqual(self.result['truth']['p'], mask[:, hs.INNER].mean())
        self.assertTrue(self.result['decision']['success'])
        self.assertTrue(self.result['decision']['specificity'])
        self.assertEqual(self.result['decision'], self.result['by_path']['R'])
        self.assertFalse(self.result['by_path']['NA']['success'])
        self.assertEqual(self.v['coverage'].shape, (len(x), 6, 5, 2))
        self.assertEqual(self.v['bias'].shape, (len(x), 6, 5, 12))
        row = self.result['steps']['12']['paths']['R']['cells']
        self.assertEqual(row['NN']['iou']['mean'], 1.)
        self.assertEqual(row['NN']['recall']['mean'], 1.)
        self.assertEqual(row['NN']['fpr']['mean'], 0.)
        self.assertEqual(row['NN']['coverage']['mean'], .5)
        self.assertAlmostEqual(row['NN']['fg_rmse']['mean'], .3)
        self.assertEqual(row['NN']['bias']['mean'], 0.)
        self.assertAlmostEqual(row['OP']['ap']['mean'], mask[mask.any(1)].mean())
        self.assertEqual(self.result['steps']['6']['paths']['R']['cells']['NN']['fpr']['mean'], 0.)
        json.dumps([self.result, self.rel], allow_nan=False)

    def test_crossed_interaction_and_path(self):
        x, mask, arrays, cuts = self.data
        p = arrays['prob']
        boot = np.random.default_rng(13310111).integers(len(x)//2, size=(10000, len(x)//2))

        def check(v, d):
            self.assertAlmostEqual(v['mean'], d[0])
            np.testing.assert_allclose(v['ci95'], np.percentile(d[1:], [2.5, 97.5]), atol=1e-12)

        def average(a):
            return np.r_[a.mean(), a.reshape(-1, 2)[boot].mean((1, 2))]

        def gap(q):
            diff = p[:, q, 3, 1][:, hs.INNER] - mask[:, hs.INNER]
            return abs(average(diff.mean(1)))

        # Bias crosses zero in this example. Resample before taking the absolute value.
        rows = self.result['steps']['2']
        ob = rows['paths']['OB']['effects']
        check(ob['NN-NP']['gain'], gap(5)-gap(3))
        check(ob['interaction']['gain'], gap(2)-gap(3)-gap(0)+gap(1))
        f = p[:, 3, 2, 1]-p[:, 3, 4, 1]
        check(rows['path_effects']['NN']['NA-NB']['p'], average(f[:, hs.INNER].mean(1)))

        def pair_sum(val):
            return np.r_[val.sum(), val.reshape(-1, 2)[boot].sum((1, 2))]

        truth = mask[:, hs.INNER]
        g = p[:, 3, 3, 1][:, hs.INNER] * truth
        check(rows['paths']['OB']['cells']['NN']['fg_p'], pair_sum(g.sum(1))/pair_sum(truth.sum(1)))
        pos = mask.any(1)
        val = np.zeros(len(x))
        for i in np.flatnonzero(pos):
            m = mask[i]
            def ap(q):
                s = p[i, q, 3, 1]
                return np.mean([m[s >= t].mean() for t in s[m]])
            val[i] = ap(3)-ap(5)
        check(ob['NN-NP']['ap'], pair_sum(val)/pair_sum(pos))

    def test_reliability(self):
        _, mask, arrays, _ = self.data
        count = 0
        for r in self.rel:
            if r['step'] == 12 and r['cell'] == 'NN' and r['path'] == 'R':
                count += r['count']
                if r['count']:
                    self.assertEqual(r['p'], r['observed'])
                    self.assertEqual(r['brier'], 0.)
        self.assertEqual(count, mask.size)
        rows = [r for r in self.rel if r['step'] == 6 and r['cell'] == 'OO'
                and r['path'] == 'OA' and r['region'] == 'inner' and r['count']]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['count'], len(mask)*64)
        self.assertAlmostEqual(rows[0]['observed'], mask[:, hs.INNER].mean())


if __name__ == '__main__':
    unittest.main()
