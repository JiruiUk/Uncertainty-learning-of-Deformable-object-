"""Synthetic pixel tests. No archives or simulator are used."""
import unittest

import numpy as np

from research.nlpair.pixels import measure


def synthetic():
    rng = np.random.default_rng(14321101)
    xyz = rng.uniform(0, .03, (720, 3))
    # Deliberately interleave both cameras and repeat physical nodes between views.
    ix = rng.permutation(np.r_[np.arange(27), 720 + np.arange(27)])
    b = rng.normal(size=(2 * len(ix), 16))
    valid = np.zeros((16, 2, 720), bool)
    valid.reshape(16, -1)[:, ix] = True
    valid.reshape(16, -1)[np.arange(16), ix[:16]] = False
    y = rng.normal(size=(16, 2, 720, 2))
    y[~valid] = np.nan
    return y, valid, b, xyz, ix


class PixelReadout(unittest.TestCase):
    def test_dense_covariance_and_individual_masks(self):
        y, v, b, xyz, ix = synthetic()
        got = measure(y, v, b, xyz, ix)
        cam, node = divmod(ix, 720)
        dist2 = np.square(xyz[node, None] - xyz[None, node]).sum(-1)
        corr = np.exp(-dist2/(2*.010**2)) * (cam[:, None] == cam)
        # Build both xy channels explicitly before restricting the covariance.
        full = .35**2 * np.kron(.8*np.eye(ix.size) + .2*corr, np.eye(2))
        common = full[32:, 32:]
        px = y[:, cam, node].reshape(16, -1)
        delta = px[:, 32:] - px[0, 32:]
        w = np.linalg.pinv(b[32:])
        np.testing.assert_allclose(got['R'], w@common@w.T, atol=1e-13)
        np.testing.assert_allclose(got['gram'], delta@np.linalg.inv(common)@delta.T, atol=1e-10)
        np.testing.assert_allclose(got['coeff'], px[:, 32:]@w.T, atol=1e-12)
        for i in range(len(y)):
            sel = np.isfinite(px[i])
            ref = np.linalg.pinv(b[sel])@px[i, sel]
            np.testing.assert_allclose(got['own'][i], ref, atol=1e-12)
        self.assertAlmostEqual(got['keep'], (len(ix)-16)/len(ix))
        self.assertLess(got['audit'], 1e-9)

    def test_signed_increments_and_common_offset(self):
        y, v, b, xyz, ix = synthetic()
        v[:, 1] = False  # One fully occluded view.
        q = np.arange(16)/16.
        scale = np.arange(16, dtype=float) - 7.
        scale[0] = 0.
        y.reshape(16, 1440, 2)[:, ix] = (scale[:, None] * (b @ q)).reshape(16, -1, 2)
        a = measure(y, v, b, xyz, ix)
        z = measure(y + np.arange(1440).reshape(1, 2, 720, 1)/50., v, b, xyz, ix)
        for key in ('coeff', 'own'):
            np.testing.assert_allclose(a[key], scale[:, None] * q, atol=1e-11)
        np.testing.assert_allclose(a['gram'], z['gram'], atol=1e-10)
        np.testing.assert_allclose(a['gram'], np.outer(scale, scale)*a['gram'][8, 8], atol=1e-10)
        self.assertGreater(a['gram'][8, 8], 0.)

    def test_invalid_design_or_visible_data(self):
        y, v, b, xyz, ix = synthetic()
        with self.assertRaises(ValueError):
            measure(y, v, b*0., xyz, ix)
        with self.assertRaises(ValueError):
            measure(y, v & False, b, xyz, ix)
        dup = ix.copy()
        dup[0] = dup[1]
        with self.assertRaises(ValueError):
            measure(y, v, b, xyz, dup)
        y[1].reshape(-1, 2)[ix[0]] = np.nan  # Visible only on individual masks.
        with self.assertRaises(ValueError):
            measure(y, v, b, xyz, ix)


if __name__ == '__main__':
    unittest.main()
