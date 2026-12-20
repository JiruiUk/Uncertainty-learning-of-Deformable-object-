"""Synthetic sensor checks. These tests require no Newton files."""
from pathlib import Path
import hashlib
import io
import json
import tarfile
import tempfile
import unittest

import numpy as np

from research.geometry import volume_sensor as vs


class TestVolumeSensor(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.n, m = 11, 32
        self.a = 135
        # Include the same surface nodes from both views and scramble order.
        self.ix = rng.permutation(np.r_[np.arange(16), 720+np.arange(16)])
        self.points = rng.normal(size=(720, 3))*.01
        self.B = rng.normal(size=(2*m, 16))
        self.y = rng.normal(size=(self.n, 2*m))
        self.v = np.ones((self.n, m), bool)
        self.v[0, 1] = self.v[1, 0] = self.v[2, 1] = False
        self.expected = self.own()
        view, node = divmod(self.ix, 720)
        p = self.points[node]
        d = np.square(p[:, None]-p[None]).sum(-1)
        k = np.exp(-d/.0002)*(view[:, None] == view[None])
        self.C = .35**2*np.kron(.8*np.eye(m)+.2*k, np.eye(2))
        W = np.linalg.pinv(self.B)
        self.R = W@self.C@W.T

    def own(self):
        return np.stack([np.linalg.lstsq(self.B[mask], row[mask], rcond=None)[0]
                         for row, mask in zip(self.y, self.v.repeat(2, 1))])

    def reduce(self):
        return vs._action(self.a, self.y, self.v, self.ix, self.B, self.points,
                          self.R, self.expected)

    def test_grams_against_native_precision(self):
        (dense, small, rest, random), audit = self.reduce()
        rows = self.v.all(0).repeat(2)
        C = self.C[np.ix_(rows, rows)]
        Y = self.y[:, rows]
        Y -= Y.mean(0)
        W = np.linalg.pinv(self.B[rows])
        Z = Y@W.T
        np.testing.assert_allclose(dense, Y@np.linalg.solve(C, Y.T), atol=1e-10)
        np.testing.assert_allclose(small, Z@np.linalg.solve(W@C@W.T, Z.T), atol=1e-10)
        np.testing.assert_allclose(dense, small+rest, atol=1e-10)
        rng = np.random.default_rng([20122901, self.a])
        Q = np.linalg.qr(rng.standard_normal((rows.sum(),16)))[0]
        control = np.linalg.solve(np.linalg.cholesky(C), Y.T).T@Q
        np.testing.assert_allclose(random, control@control.T, atol=1e-10)
        self.assertGreaterEqual(np.linalg.eigvalsh(rest).min(), -1e-9)
        self.assertEqual(audit['common_tracks'], 30)
        json.dumps(audit, allow_nan=False)

    def test_blind_intersection_excludes_any_missing_track(self):
        ref = self.reduce()[0]
        self.y[:, :4] += 50
        self.expected = self.own()
        np.testing.assert_allclose(self.reduce()[0], ref, atol=1e-10)
        self.y += np.arange(self.y.shape[1])
        self.expected = self.own()
        np.testing.assert_allclose(self.reduce()[0], ref, atol=1e-10)
        self.a = 47
        other = self.reduce()[0]
        np.testing.assert_allclose(other[:3], ref[:3], atol=1e-10)
        self.assertFalse(np.allclose(other[-1],ref[-1]))
