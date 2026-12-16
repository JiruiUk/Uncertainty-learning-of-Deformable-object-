"""Synthetic checks for the H comparison. No files or Newton calls."""
import json
import unittest
import numpy as np
from scipy.stats import kstest
from .. import cigi
from .. import hloop_metrics as score
from ..matched_feedback_score import individual_ap


def synthetic(n=48):
    rng = np.random.default_rng(23781)
    order = rng.permutation(n)
    mask = np.zeros((n, 216), dtype=bool)
    mask[::2, :3] = True
    # Also exercise a double-positive and a double-negative pair.
    mask[1, :3] = True
    mask[2] = False
    cuts = {kind: {str(t): dict(threshold=value) for t in (6, 12)}
            for kind, value in [('target_ig', .75), ('random', .25)]}
    obs = np.zeros((n, 216))
    data = {}
    old = np.stack([rng.choice(cigi.D, 12, replace=False) for _ in order])
    new = np.roll(old, 1, axis=1)
    random = np.stack([rng.choice(cigi.D, 12, replace=False) for _ in order])
    old_ranking = np.round(rng.random(obs.shape), 1)
    for arm in score.ARMS:
        path = random if arm.endswith('R') else old if arm[1] == 'O' else new
        if arm.endswith('B'):
            path = path.reshape(-1, 2, 12)[:, ::-1].reshape(n, 12)
        data[arm + '_actions'] = path.copy()
        data[arm + '_forecast'] = np.broadcast_to(np.arange(12)[None, :, None], (n, 12, 3))
        p = old_ranking.copy()
        if arm == 'NNA':
            p = mask * .9
        if arm in ('OR', 'NR', 'NNB'):
            p = np.full_like(obs, .5)
        draws = rng.normal(size=(n, 2, 2048)).round(1)
        for step in range(1, 13):
            data[f'{arm}_prob_{step}'] = p
            data[f'{arm}_mean_{step}'] = obs
            data[f'{arm}_var_{step}'] = np.full_like(obs, 1-step/20)
            data[f'{arm}_bounds_{step}'] = np.broadcast_to(
                np.array([-1., 1.])[None, None, :, None], (n, 2, 2, 216))
            if step in (6, 12):
                data[f'{arm}_rankdraws_{step}'] = draws
    return obs, mask, order, data, cuts, 1.


class PairedScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = synthetic()
        cls.res, cls.v = score.analyze(*cls.args)

    def test_gain_bootstrap(self):
        x, mask, order, data, _, _ = self.args
        n = len(order)
        pos = mask.any(1)
        arms = {a: individual_ap(mask[pos], data[f'{a}_prob_12'][pos]) for a in score.ARMS}
        gain = arms['NNA'] - arms['NNB'] - arms['OOA'] + arms['OOB']
        np.testing.assert_allclose(self.v['delta_G_12_ap'], gain, atol=1e-12)
        self.assertTrue(self.res['success'])
        self.assertTrue(self.res['positive_gain'])
        self.assertTrue(self.res['better_paths'])
        self.assertTrue(self.res['beats_random'])
        np.testing.assert_array_equal(self.v['G_old_12_ap'], 0.)
        np.testing.assert_allclose(self.v['A_path_new_inference_12_ap'], arms['NNA'] - arms['NOA'])
        np.testing.assert_allclose(self.v['G_inference_new_paths_12_ap'], gain)
        values = np.zeros(n)
        values[pos] = arms['NNA'] - arms['OOA']
        pairs = np.random.default_rng(13310111).integers(0, n//2, (10000, n//2))
        sample = values.reshape(-1, 2)[pairs].sum((1, 2)) / pos.reshape(-1, 2)[pairs].sum((1, 2))
        ci = self.res['steps']['12']['contrasts']['delta_A']['ap']['ci95']
        np.testing.assert_allclose(ci, np.percentile(sample, [2.5, 97.5]), atol=1e-12)
        json.dumps(self.res, allow_nan=False)

    def test_controls_and_paths(self):
        for k, step in self.res['steps'].items():
            sh = step['paths']['OOA_NNA']
            np.testing.assert_allclose(sh['common'], int(k)-1 if int(k)<12 else 12)
            self.assertEqual(sh['same_step'], 0.)
            np.testing.assert_allclose(sh['overlap'], sh['common']/int(k))
            for arm in score.ARMS:
                q = step['arms'][arm]
                np.testing.assert_allclose(q['variance_drop_pp'], 5.)
                self.assertAlmostEqual(q['chi']['mean'], int(k)-1)
                self.assertEqual('holm' in q, int(k) in (6, 12))
                dist = np.array(step['action_probabilities'][arm])
                self.assertEqual(len(dist), 150)
                self.assertAlmostEqual(dist.sum(), 1.)
                np.testing.assert_allclose(dist[cigi.D].sum(), 1.)
            if int(k) in (6, 12):
                for arm, value in [('OR', 1.), ('NR', 1.), ('NNB', 0.)]:
                    for metric in ('recall', 'fpr'):
                        self.assertEqual(step['arms'][arm][metric]['mean'], value)
        _, mask, _, data, _, _ = self.args
        draws = data['NR_rankdraws_6'][::2].reshape(len(mask)//2, -1)
        _, jitter = cigi.ranks(len(mask))
        ranks = ((draws < 0).sum(1) + jitter * (1 + (draws == 0).sum(1))) / 4097
        np.testing.assert_allclose(self.v['NR_6_ranks'], ranks)
        self.assertAlmostEqual(self.res['steps']['6']['arms']['NR']['p'], kstest(ranks, 'uniform').pvalue)
        rows = [self.res['steps'][t]['arms'][arm] for t in ('6', '12') for arm in score.ARMS]
        high = 0
        for i, row in enumerate(sorted(rows, key=lambda z: z['p'])):
            high = min(1., max(high, (20-i)*row['p']))
            self.assertAlmostEqual(high, row['holm'])

    def test_partner_or_random_corruption(self):
        data = self.args[3]
        for key in ('NNB_actions', 'OR_actions', 'ONA_actions'):
            corrupted = {**data, key: data[key][::-1]}
            with self.assertRaises(AssertionError):
                score._validate_actions(corrupted, len(self.args[2]))

    def test_gain_alone_insufficient(self):
        x, mask, order, data, cuts, u = self.args
        # An inferior partner inflates G although the absolute own AP has not improved.
        weak = dict(data, NNA_prob_12=data['OOA_prob_12'])
        res, _ = score.analyze(x, mask, order, weak, cuts, u)
        main = res['steps']['12']['contrasts']
        self.assertGreater(main['delta_G']['ap']['ci95'][0], 0.)
        self.assertEqual(main['delta_A']['ap']['mean'], 0.)
        self.assertFalse(res['success'])

    def test_must_beat_random_and_partner(self):
        x, mask, order, data, cuts, u = self.args
        for key, arm in [('A_new_random', 'NR'), ('G_new', 'NNB')]:
            tied = {**data, arm+'_prob_12': data['NNA_prob_12'], 'OOB_prob_12': data['NNA_prob_12']}
            res, _ = score.analyze(x, mask, order, tied, cuts, u)
            main = res['steps']['12']['contrasts']
            self.assertEqual(main[key]['ap']['ci95'][0], 0.)
            for other in set(score.PRIMARY) - {key}:
                self.assertGreater(main[other]['ap']['ci95'][0], 0.)
            self.assertFalse(res['success'])


if __name__ == '__main__':
    unittest.main()
