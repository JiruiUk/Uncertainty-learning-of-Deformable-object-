"""Synthetic-only tests. The archive and deployment matrices are mocked."""
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.linalg import block_diag, solve_triangular
from scipy.special import ndtr

from research.nlpair import audit as nlpair_audit
from research.nlpair import spatial as nlpair_spatial


def fixture():
    rng = np.random.default_rng(6192)
    mu = rng.normal(size=(150, 16))
    H = rng.normal(scale=.032, size=(150, 16, 216))
    U = rng.normal(scale=.20, size=(1200, 12))
    C = U @ U.T + np.diag(rng.uniform(.8, 1.8, size=1200))
    B = np.array([np.diag(rng.uniform(.1, s, size=216)) for s in (.5, 2., 40.)])
    pi = np.array([.15, .6, .25])
    x = rng.normal(scale=.70, size=(24, 1, 216)).repeat(17, axis=1)
    for k in range(3):
        start = 1+5*k
        x[:, start:start+3, 4*k:4*k+2] += np.log([2., 6., 18.])[:, None]
        x[:, start+3:start+5, 4*k+2:4*k+4] += np.log(6.)
        x[:, start+4, 4*k:4*k+2] += np.log(6.)
    x[:, -1] = x[:, 7]
    actions = np.array([rng.choice(np.where(np.arange(150)%6>=3)[0], 12, replace=False)
                        for _ in range(24)])
    y = mu[actions][:, :, None] + np.einsum('gtap,gjp->gtja', H[actions], x)
    y += rng.normal(scale=.032, size=y.shape)
    A = rng.normal(scale=.1, size=(24, 12, 16, 16))
    R = A @ A.swapaxes(-1, -2) + np.eye(16)
    # Synthetic full pixels also include discarded coordinates.
    white = np.linalg.solve(np.linalg.cholesky(R), (y-y[:, :, :1]).swapaxes(-1, -2))
    ext = np.concatenate([white, rng.normal(scale=.05, size=(24, 12, 4, 17))], axis=2)
    gram = ext.swapaxes(-1, -2) @ ext
    return dict(x=x, actions=actions, coeff=y, R=R, gram=gram), (mu, {'N':H}, C, B, pi)


class Audit(unittest.TestCase):
    def test_synthetic_backgrounds(self):
        data, model = fixture()
        mu, H, C, B, pi = model
        with patch('research.nlpair.audit.np.load', return_value=nullcontext(data)) as archive:
            result = nlpair_audit.run(Path('synthetic'), model)
        self.assertEqual(archive.call_args.args[0], Path('synthetic/signals.npz'))
        expected = dict(attenuation=[], depth=[], interaction=[], loss=[])
        for i, a in enumerate(data['actions']):
            idx = (16*(3*(a//6)+a%6-3)[:, None]+np.arange(16)).ravel()
            c = C[np.ix_(idx, idx)]
            h = H['N'][a].reshape(192, 216)
            y = data['coeff'][i].transpose(1, 0, 2).reshape(17, 192)
            x = data['x'][i]
            L = np.linalg.cholesky(c)
            d = solve_triangular(L, (y-y[0]).T, lower=True).T
            q = solve_triangular(L, h @ (x-x[0]).T, lower=True).T
            alpha = lambda j: d[j] @ q[j] / (q[j] @ q[j])
            norm = np.linalg.norm
            expected['attenuation'].append((norm(d[8])/np.log(18))/(norm(d[6])/np.log(2)))
            expected['depth'].append(alpha(7)-alpha(2))
            expected['interaction'].append(norm(d[10]-d[7]-d[9])/norm(d[[7,9]]))
            G = data['gram'][i].sum(axis=0)
            sq = G[7,7]+G[9,9]-2*G[7,9]
            R = block_diag(*data['R'][i])
            E = np.random.default_rng([14410102, i, 12]).standard_normal((192, 256))
            noise = np.linalg.cholesky(R) @ np.column_stack([E, -E])
            out = nlpair_spatial.one(y[7], y[9], x[7]-x[0], x[9]-x[0], x[0], h,
                                     mu[a].ravel(), c, R, B, pi, sq, noise)
            expected['loss'].append(ndtr(np.sqrt(sq)/2)-out['unknown_acc'])
        draw = np.random.default_rng(14410111).integers(24, size=(10000, 24))
        self.assertEqual(set(result), set(expected))
        for key, values in expected.items():
            item = result[key]
            self.assertEqual(set(item), {'mean', 'ci', 'values'})
            self.assertIsInstance(item['values'], list)
            self.assertIsInstance(item['ci'], list)
            np.testing.assert_allclose(item['values'], values, atol=1.e-12, rtol=1.e-12)
            mean = (lambda x: np.exp(np.log(x).mean(axis=-1))) if key=='attenuation' else (
                lambda x: np.mean(x, axis=-1))
            self.assertAlmostEqual(item['mean'], mean(values), places=12)
            np.testing.assert_allclose(item['ci'], np.quantile(mean(np.array(values)[draw]),
                                                               [.025, .975]), atol=1.e-12)

    def test_degenerate_ratio_stops(self):
        data, model = fixture()
        data['coeff'][0, :, 6] = data['coeff'][0, :, 0]
        with patch('research.nlpair.audit.np.load', return_value=nullcontext(data)):
            with self.assertRaises(ValueError):
                nlpair_audit.run(Path('synthetic'), model)


if __name__ == '__main__':
    unittest.main()
