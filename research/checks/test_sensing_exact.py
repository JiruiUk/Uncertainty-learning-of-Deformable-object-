"""Checks on support, observation masking and exact policy evaluation."""
import itertools
import unittest

import numpy as np

from research.sensing import exact as ex


class TestExactLocalization(unittest.TestCase):
    def test_two_bit_information_and_accuracy(self):
        # Success flags are independent of T. Erasure is a third output.
        p, r = 0.65, 0.8
        law = np.zeros((3, 2, 3))
        for s, t, donor, correct, reveal in itertools.product(range(2), repeat=5):
            w = (p if correct else 1 - p) * (r if reveal else 1 - r) / 8
            y = s if correct else 1 - s
            for i, success in enumerate((y == s, donor == s, reveal)):
                law[i, t, t if success else 2] += w
        np.testing.assert_allclose(law.sum((1, 2)), 1)
        prob = law / law.sum(1, keepdims=True)
        np.testing.assert_allclose(prob[:, :, 2], 0.5)
        np.testing.assert_allclose(prob[:, 0, 0], 1)
        np.testing.assert_allclose(prob[:, 1, 1], 1)
        info = (law * np.log2(2 * np.where(prob == 0, 1, prob))).sum((1, 2))
        np.testing.assert_allclose(info, [p, 0.5, r])
        np.testing.assert_allclose(law.max(1).sum(1), [0.825, 0.75, 0.9])

    def test_ties(self):
        self.assertEqual(ex.best([1 + 0.5e-12, 1, 1]), 0)
        self.assertEqual(ex.best([1 + 1.5e-12, 1, 1]), 1)

    def test_identical_sensor_labels(self):
        # Synthetic two-state null. Querying any three detectors is equivalent.
        sensor = np.tile([0.3, 0.7], (8, 1))
        tree = ex.tree(sensor)
        self.assertEqual(set(tree.values()), {(0, 1, 2)})
        paths = ex.leaves(sensor, tree)
        a = ex.risk(sensor, sensor, paths)
        self.assertAlmostEqual(sum(m for _, _, m in paths), 1)
        self.assertEqual(len(paths), 8)
        self.assertAlmostEqual(a.excess, 0)
        self.assertGreater(a.m, 0)
        self.assertLess(a.m, 0.5)
        self.assertAlmostEqual(a.m, ex.exhaustive(sensor))
        self.assertEqual(ex.static(sensor), (0, 1, 2))

    def test_oracle_reference(self):
        # Eight different likelihoods over three sources, no benchmark outcomes.
        sensor = np.random.default_rng(2403).uniform(0.08, 0.92, (8, 3))
        assumed = 1 - sensor
        for arm in ("brier", "ig"):
            policy = ex.tree(sensor, arm)
            self.assertEqual(set(policy), set(ex.BITS))
            for bits in ex.BITS:
                self.assertEqual(len(set(policy[bits])), 3)
                for other in ex.BITS:
                    for step in range(3):
                        if bits[:step] == other[:step]:
                            self.assertEqual(policy[bits][step], policy[other][step])
            a = ex.leaves(sensor, policy)
            b = ex.partner(sensor, a)
            for paths in (a, b):
                risks = ex.risk(sensor, assumed, paths)
                self.assertAlmostEqual(risks.q - risks.m, risks.excess)
                self.assertAlmostEqual(sum(m for _, _, m in paths), 1)
            if arm == "brier":
                self.assertAlmostEqual(ex.risk(sensor, assumed, a).m, ex.exhaustive(sensor))
            self.assertLess(ex.partner_check(sensor, assumed, policy, b), ex.TOL)

    def test_selection_keeps_recipient_law(self):
        sensor = np.random.default_rng(24).uniform(0.01, 0.99, (8, 4))
        leaves = ex.leaves(sensor, ex.tree(sensor))
        for a, bits, p in ex.partner(sensor, leaves):
            pa = sum(m for schedule, _, m in leaves if schedule == a)
            outcome = ex.posterior(sensor, a, bits)
            self.assertAlmostEqual(pa * outcome[0], p)
            np.testing.assert_allclose(outcome[1].sum(), 1.0)


if __name__ == "__main__":
    unittest.main()
