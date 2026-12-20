"""Synthetic, CPU-only checks for the frozen static-path comparison."""
import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import kstest

from research import cigi
from research.sensing import metrics as scoring
from research.matched_feedback_score import individual_ap


def synthetic():
    rng = np.random.default_rng(54145)
    n = 60
    order = rng.permutation(n)
    x = np.zeros((n, 216))
    # Repeat a double-positive, a mixed pair in both orders and a double-negative.
    pos = np.resize(np.array([1, 1, 1, 0, 0, 1, 0, 0], bool), n)
    mask = np.zeros_like(x, dtype=bool)
    mask[pos, :3] = True
    cuts = {s: {str(t): dict(threshold=v) for t in (6, 12)}
            for s, v in [('random', .25), ('target_ig', .75)]}
    a = np.stack([rng.choice(cigi.D, size=12, replace=False) for _ in order])
    paths = {'A': a, 'B': a[np.arange(n) ^ 1], 'R': a[:, ::-1],
             'S': np.tile(cigi.D[:12], (n, 1))}
    data = {}
    for arm, sequence in paths.items():
        data[arm + '_actions'] = sequence.copy()
        data[arm + '_forecast'] = np.zeros((n, 12, 3))
        probs = np.full_like(x, .5)
        if arm == 'A':
            probs = mask.astype(float) * .95
        if arm == 'B':
            probs = rng.random(x.shape).round(1)
        if arm == 'S':
            probs[::3] = mask[::3].astype(float) * .75
        for k in range(1, 13):
            data[f'{arm}_prob_{k}'] = probs
            data[f'{arm}_mean_{k}'] = x
            data[f'{arm}_var_{k}'] = np.full_like(x, 1 - .05 * k)
            data[f'{arm}_bounds_{k}'] = np.broadcast_to(
                np.array([-1., 1.])[None, None, :, None], (n, 2, 2, 216))
            if k in (6, 12):
                data[f'{arm}_rankdraws_{k}'] = rng.normal(size=(n, 2, 2048)).round(1)
    return x, mask, order, data, cuts, 1.


class TestStaticMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = synthetic()
        cls.res, cls.vec = scoring.analyze(*cls.args)
        n = len(cls.args[2])
        cls.pairs = np.random.default_rng(13310111).integers(n//2, size=(10000, n//2))

    def test_pair_resampling_and_positive_restriction(self):
        _, mask, order, data, _, _ = self.args
        positive = mask.any(1)
        pp = positive & positive[np.arange(len(order)) ^ 1]
        np.testing.assert_array_equal(self.vec['double_positive'], pp)
        self.assertTrue(self.res['primary']['passed'])
        self.assertTrue(self.res['joint_success'])
        for keep, metric in [(positive, 'ap'), (pp, 'ap_double_positive')]:
            target = mask[keep]
            scores = {a: individual_ap(target, data[f'{a}_prob_12'][keep]) for a in 'ABS'}
            for right in 'SB':
                delta = np.zeros(len(order))
                delta[keep] = scores['A'] - scores[right]
                counts = keep.reshape(-1, 2)[self.pairs].sum((1, 2))
                sums = delta.reshape(-1, 2)[self.pairs].sum((1, 2))
                expected = np.percentile(sums[counts > 0] / counts[counts > 0], [2.5, 97.5])
                result = self.res['steps']['12']['contrasts']['A_' + right][metric]
                np.testing.assert_allclose(result['ci95'], expected, atol=1e-12)
                self.assertAlmostEqual(result['mean'], delta[keep].mean())
                np.testing.assert_allclose(self.vec[f'A_{right}_12_{metric}'], delta[keep])
        json.dumps(self.res, allow_nan=False)

    def test_thresholds_ranks_and_holm(self):
        _, mask, _, data, _, _ = self.args
        tests = []
        for step in (6, 12):
            arms = self.res['steps'][str(step)]['arms']
            for arm, value in [('S', 0.), ('R', 1.)]:
                for metric in ('recall', 'fpr'):
                    self.assertEqual(arms[arm][metric]['mean'], value)
            _, jitter = cigi.ranks(len(mask))
            for arm in scoring.ARMS:
                draws = data[f'{arm}_rankdraws_{step}'][::2].reshape(len(mask)//2, -1)
                ranks = ((draws < 0).sum(1) + jitter * (1 + (draws == 0).sum(1))) / 4097
                self.assertAlmostEqual(arms[arm]['p'], kstest(ranks, 'uniform').pvalue)
                tests.append(arms[arm])
        high = 0.
        self.assertEqual(len(tests), 8)
        for j, row in enumerate(sorted(tests, key=lambda r: r['p'])):
            high = min(1., max(high, (8-j)*row['p']))
            self.assertAlmostEqual(row['holm'], high)

    def test_auc_paired_interval_with_tied_scores(self):
        _, mask, _, data, _, _ = self.args
        pos = mask.any(1)
        auc = {}
        for arm in 'SB':
            scores = data[f'{arm}_prob_12'].max(1)
            wins = scores[pos, None] - scores[None, ~pos]
            wins = (wins > 0) + .5 * (wins == 0)
            w = np.stack([np.bincount(d, minlength=len(pos)//2) for d in self.pairs]).repeat(2, 1)
            denom = w[:, pos].sum(1) * w[:, ~pos].sum(1)
            valid = denom > 0
            auc[arm] = ((w[valid][:, pos] @ wins)*w[valid][:, ~pos]).sum(1)/denom[valid]
            self.assertAlmostEqual(self.res['steps']['12']['arms'][arm]['auc'], wins.mean())
        expected = np.percentile(auc['S'] - auc['B'], [2.5, 97.5])
        result = self.res['steps']['12']['contrasts']['S_B']['auc']
        np.testing.assert_allclose(result['ci95'], expected, atol=1e-12)

    def test_curves_and_tables(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            scoring.save_rows(folder, self.res)
            for name, size in [('trajectory', 48), ('comparisons', 72)]:
                with (folder/(name+'.csv')).open(encoding='utf-8', newline='') as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), size)
                self.assertTrue({'step','code','ap','ap_low','ap_high','brier','coverage','U'} <= set(rows[0]))
        for step, block in self.res['steps'].items():
            self.assertEqual(len(block['contrasts']), 6)
            for row in block['arms'].values():
                self.assertAlmostEqual(row['variance_drop_pp'], 5.)
                self.assertAlmostEqual(row['U']['mean'], 1 - .05 * int(step))
            self.assertAlmostEqual(block['arms']['R']['brier']['mean'], .25)
            self.assertAlmostEqual(block['arms']['A']['brier']['mean'], self.args[1].mean() * .05**2)
            self.assertEqual('auc' in block['contrasts']['A_S'], int(step) in (6, 12))
            for metric in ('ap', 'coverage', 'fg_rmse', 'brier', 'U', 'drop_pp'):
                delta = lambda pair: block['contrasts'][pair][metric]['mean']
                self.assertAlmostEqual(delta('A_S'), delta('A_B')-delta('S_B'))

    def test_bad_paths_rejected(self):
        _, _, order, data, _, _ = self.args
        for arm in 'ABRS':
            seq = data[arm+'_actions'].copy()
            if arm in 'ABS':
                seq[0] = seq[0, ::-1]
            else:
                seq[0, 1] = seq[0, 0]
            with self.assertRaises(AssertionError):
                scoring._validate_actions({**data, arm+'_actions': seq}, len(order))

    def test_ties_prevent_superiority(self):
        x, mask, order, data, cuts, u = self.args
        for arm in 'SB':
            tied = {**data, arm+'_prob_12': data['A_prob_12']}
            res, _ = scoring.analyze(x, mask, order, tied, cuts, u)
            self.assertEqual(res['steps']['12']['contrasts']['A_'+arm]['ap']['ci95'], [0., 0.])
            self.assertEqual(res['primary']['passed'], arm == 'B')
            self.assertFalse(res['joint_success'])


if __name__ == '__main__':
    unittest.main()
