"""Synthetic checks for the force and indentation conditional likelihood."""
import unittest
import numpy as np

from research.elasticity import scale_law as law


class ScaleLaw(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(15180101)
        n = 320
        cls.groups = np.repeat(np.arange(4), n // 4)
        cls.s = rng.normal(size=n)
        cls.Z = rng.normal(size=(n, 12, 16))
        cls.Z[:, :, 0] += cls.s[:, None] * .3
        cls.Z = cls.Z * rng.uniform(.1, 5., size=(12, 16)) + 3.
        cls.a = rng.normal(size=(12, 4))
        cls.b = rng.uniform(.6, 2., size=(12, 4))
        matrix = rng.normal(size=(48, 192)) / 75
        cls.B = matrix * (np.arange(48)[:, None] // 4 >= np.arange(192) // 16)
        shared = rng.normal(size=(n, 1, 1)) * .012
        cls.Y = (cls.a + cls.b * cls.s[:, None, None] +
                 (cls.Z.reshape(n, -1) @ cls.B.T).reshape(n, 12, 4) +
                 shared + rng.normal(size=(n, 12, 4)) * .009)
        cls.m = law.fit(cls.Z, cls.Y, cls.s, cls.groups)

    def test_recovery(self):
        m = self.m
        self.assertLess(np.sqrt(np.mean((m['b'] - self.b)**2)), .015)
        self.assertLess(np.sqrt(np.mean((m['B'] - self.B)**2)), .003)
        self.assertLess(np.sqrt(np.mean((m['a'] - self.a)**2)), .11)
        self.assertTrue(0 < m['shrinkage'] < 1)
        self.assertEqual(m['ridge'], law.GRID[np.argmin(m['ridge_scores'])])
        self.assertTrue(np.linalg.eigvalsh(m['C']).min() > 0)
        np.testing.assert_allclose(m['C'].diagonal(), m['cal_res'].var(0), rtol=1e-12)
        self.assertGreater(m['C'][0, 4], 0)

    def test_fold_residuals(self):
        # Independently solve the standardized ridge normal equations for
        # the second contact and compare the first calibration fold.
        train = self.groups != 0
        z = self.Z[:, :2].reshape(len(train), -1)
        z = (z - z[train].mean(0)) / z[train].std(0)
        u = np.column_stack([np.ones(len(train)), self.s, z])
        G = u[train].T @ u[train]
        G[2:, 2:] += np.eye(32) * train.sum() * self.m['ridge']
        v = np.linalg.solve(G, u[train].T @ self.Y[train, 1])
        err = self.Y[~train, 1] - u[~train] @ v
        np.testing.assert_allclose(self.m['cal_res'][~train, 4:8], err, atol=1e-12)

    def test_no_future(self):
        z, y = self.Z[:3].copy(), self.Y[:3].copy()
        for cols in ([0, 1, 2, 3], [0, 1, 2], [3]):
            for t in (1, 6, 11):
                self.assertTrue(np.all(self.m['B'][:4*t, 16*t:] == 0))
                a, b = law.transform(self.m, z[:, :t], y[:, :t], cols)
                z2, y2 = z.copy(), y.copy()
                z2[:, t:] += 8.
                y2[:, t:] -= 3.
                y2[:, :, np.setdiff1d(np.arange(4), cols)] += 7.
                c, d = law.transform(self.m, z2, y2, cols)
                np.testing.assert_allclose(a, c[:, :t], atol=1e-10)
                np.testing.assert_allclose(b, d[:t], atol=1e-10)

    def test_likelihood_and_increment(self):
        z, y = self.Z[:2], self.Y[:2]
        for cols in ([0, 1, 2, 3], [0, 1, 2], [3]):
            w, h = law.transform(self.m, z, y, cols)
            idx = (np.arange(12)[:, None] * 4 + cols).ravel()
            obs = (y - self.m['a']).reshape(2, -1) - z.reshape(2, -1) @ self.m['B'].T
            r = obs[:, idx]
            v = self.m['b'].ravel()[idx]
            C = self.m['C'][np.ix_(idx, idx)]
            prior_var = .4
            posterior_var = 1 / (1 / prior_var + (h*h).sum())
            posterior_mean = posterior_var * (w*h).sum((1, 2))
            gain = np.linalg.solve(C + prior_var * np.outer(v, v), prior_var * v)
            np.testing.assert_allclose(posterior_mean, r @ gain, atol=1e-10)
            self.assertAlmostEqual(posterior_var, prior_var * (1. - gain @ v), places=11)
            x = np.random.default_rng(144).normal(size=216) + .32
            g = np.full(216, 1/216.)
            J = (h*h).sum() * np.outer(g, g)
            hvec = (w*h).sum((1, 2))[:, None] * g
            log_ratio = x @ J @ x * (-.5) + hvec @ x
            delta = r - x.mean() * v
            ref = .5 * (r @ np.linalg.solve(C, r.T) -
                        delta @ np.linalg.solve(C, delta.T)).diagonal()
            np.testing.assert_allclose(log_ratio, ref, rtol=1e-10)

    def test_reject_bad_fold_and_channel(self):
        with self.assertRaises(ValueError):
            law.fit(self.Z, self.Y, self.s, self.groups % 2)
        with self.assertRaises(ValueError):
            law.transform(self.m, self.Z, self.Y, [2, 2])


if __name__ == '__main__':
    unittest.main()
