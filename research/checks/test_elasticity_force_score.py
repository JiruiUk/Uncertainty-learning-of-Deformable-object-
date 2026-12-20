"""Synthetic tests only for the conditional force probe."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.elasticity import force_score as q


class Scoring(unittest.TestCase):
    def test_pair_bootstrap(self):
        pairs = np.array([[1, 3], [0, 5], [4, 2]])
        pos = np.array([True, False, True, True, True, False])
        w = q.weights(pairs, 40)
        np.testing.assert_array_equal(w[:, pairs[:, 0]], w[:, pairs[:, 1]])
        np.testing.assert_equal(w[0], np.ones(6))
        np.testing.assert_equal(w.sum(1), np.full(len(w), 6))
        y = np.zeros((6, 3))
        x = np.arange(1, 7)[:, None] * np.array([3., 4., 12.])
        v = q.estimates('position', y, {'base': x, 'force': .5*x, 'shuffle': x}, pos, w)
        for idx, weights in enumerate(w):
            repeated = np.repeat(x[pos], weights[pos].astype(int), axis=0)
            ref = np.sqrt(np.mean(np.sum(repeated**2, axis=1)))
            self.assertAlmostEqual(v['base'][idx], ref)
            self.assertAlmostEqual(v['delta'][idx], -.5*ref)
        np.testing.assert_allclose(v['gain_pct'], 75.)
        np.testing.assert_allclose(v['net_gain_pct'], 75.)
        np.testing.assert_allclose(v['shuffle_gain_pct'], 0.)

    def test_ties_and_weights(self):
        truth = np.array([[0, 1, 1, 0], [1, 0, 0, 0]], bool)
        scores = np.array([[2, 2, 1, 0], [1, 1, 1, 1]])
        np.testing.assert_allclose(q.average_precision(truth, scores), [(.5 + 2/3)/2, .25])
        labels = truth[0]
        w = np.array([[1, 1, 1, 1], [3, 1, 0, 4], [1, 0, 3, 1]])
        for i, a in enumerate(q.auc(scores[0], labels, w)):
            y = np.repeat(labels, w[i])
            z = np.repeat(scores[0], w[i])
            d = z[y, None] - z[~y]
            self.assertAlmostEqual(a, np.mean((d > 0) + .5*(d == 0)))

    def test_paired_rule_and_integrity(self):
        rng = np.random.default_rng(933)
        pairs = rng.permutation(512).reshape(-1, 2)
        pos = rng.permutation(512) < 356
        data = dict(pairs=pairs, positive=pos)
        for target in ('position', 'size', 'contrast'):
            y = np.ones((512, 3 if target == 'position' else 1))
            data['truth__'+target] = y
            for condition in ('S', 'SZP'):
                for arm, factor in [('base', 1.), ('force', .5),
                                    ('shuffle', 1. if condition == 'S' else .4)]:
                    pred = y*(1+factor)
                    pred[~pos] = np.nan
                    data[f'12__{condition}__{target}__{arm}'] = pred
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = root/'predictions.npz'
            np.savez(p, **data)
            (root/'seal.json').write_text(json.dumps(dict(sha=hashlib.sha256(p.read_bytes()).hexdigest())))
            q.score(root)
            decisions = json.loads((root/'decision.json').read_text())['primary']
            self.assertEqual(len(decisions), 6)
            for row in decisions:
                self.assertEqual(row['supported'], row['condition']=='S')
            with (root/'metrics.csv').open(newline='') as f:
                table = {(r['condition'],r['target'],r['metric']):r for r in csv.DictReader(f)}
            self.assertAlmostEqual(float(table['S','position','base']['mean']), np.sqrt(3))
            self.assertAlmostEqual(float(table['S','lateral','force']['mean']), .5*np.sqrt(2))
            self.assertAlmostEqual(float(table['S','vertical','gain_pct']['mean']), 75.)
            self.assertAlmostEqual(float(table['S','size','gain_pct']['adjusted_low']), 75.)
            p.write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'digest'):
                q.score(root)


if __name__=='__main__':
    unittest.main()
