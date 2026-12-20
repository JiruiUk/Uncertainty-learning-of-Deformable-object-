"""Synthetic CPU checks for the frozen size-pair unknown-background decoder."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import block_diag

from research.geometry import size_lda as lda


def synthetic(axes=2):
    rng = np.random.default_rng(1005)
    groups = np.arange(9) % 3
    views = []
    for n in (5, 8, 6, 9):
        v = rng.random((9, 2, 2, n)) > .18
        v[groups != 0, :, :, -1] = False   # invisible to fold zero training
        y = rng.normal(size=(*v.shape, axes))
        y[~v] = np.nan
        p = rng.normal(size=(n, n))
        views.append((y, v, p @ p.T + .4*np.eye(n)))
    return views, groups


def reference(views, held):
    """Dense feature-space inversion independent of the production dual."""
    blocks, masks, sensors = [], [], []
    for y, valid, cov in views:
        keep = valid[~held].any((0, 1, 2))
        axes = y.shape[-1]
        m = valid[..., keep].repeat(axes, axis=-1)
        p = y[..., keep, :].reshape(m.shape)
        mean = np.nanmean(p[~held], axis=(0, 1, 2))
        blocks.append(np.where(m, p, mean))
        masks.append(m[held])
        sensors.append(np.kron(cov[np.ix_(keep, keep)], np.eye(axes)))
    x = np.concatenate(blocks, axis=-1)
    valid = np.concatenate(masks, axis=-1)
    sensor = block_diag(*sensors)
    mu = x[~held].mean((0, 2))
    r = (x[~held] - mu[None, :, None]).reshape(-1, x.shape[-1])
    w = np.linalg.solve(sensor + r.T @ r/(len(r)-2), mu[0]-mu[1])
    sd = np.sqrt(np.sum(((valid*w) @ sensor) * (valid*w), axis=-1))
    return (x[held]-mu.mean(0)) @ w, sd


class DecoderTests(unittest.TestCase):
    def test_sixteen_and_dense_against_primal(self):
        for axes in (1, 2):
            views, folds = synthetic(axes)
            prefixes = (1, 3, 4)
            m, s = lda.crossfit(views, folds, prefixes, workers=2)
            for j, k in enumerate(prefixes):
                for fold in range(3):
                    held = folds == fold
                    margin, sd = reference(views[:k], held)
                    np.testing.assert_allclose(m[held, ..., j], margin, atol=1e-11)
                    np.testing.assert_allclose(s[held, ..., j], sd, atol=1e-11)

    def test_identical_arms_and_label_swap(self):
        views, folds = synthetic()
        def flipped():
            return [(y[:, ::-1], v[:, ::-1], c) for y, v, c in views]
        m, s = lda.crossfit(views, folds, (2, 4))
        other, noise = lda.crossfit(flipped(), folds, (2, 4))
        np.testing.assert_allclose(other, -m[:, ::-1], atol=1e-11)
        np.testing.assert_allclose(noise, s[:, ::-1], atol=1e-11)
        for y, v, _ in views:
            y[:, 1] = y[:, 0]
            v[:, 1] = v[:, 0]
        m, s = lda.crossfit(views, folds, (1, 4))
        np.testing.assert_array_equal(m, 0.)
        np.testing.assert_array_equal(s, 0.)

    def test_one_test_row_independent_of_other_test_measurements(self):
        views, folds = synthetic()
        held = folds == 0
        prior = lda.crossfit(views, folds, (1, 4))
        for y, v, _ in views:
            # Keep only the first test row. Other test masks and values change.
            y[held, 1] = 1000.
            v[held, 1] = True
            v[0, 0, 1] = False
        after = lda.crossfit(views, folds, (1, 4))
        for a, b in zip(prior, after):
            np.testing.assert_array_equal(a[0, 0, 0], b[0, 0, 0])
        np.testing.assert_array_equal(after[1][0, 0, 1], 0.)

    def test_slot_order_excludes_midpoint(self):
        order = np.array([[4, 2, 3, 0, 1, 5], [1, 5, 2, 3, 0, 4]])
        expected = np.array([[[4, 0], [2, 1]], [[1, 3], [5, 0]]])
        np.testing.assert_array_equal(lda.endpoint_slots(order), expected)
        order[1, 3] = 4
        with self.assertRaises(ValueError):
            lda.endpoint_slots(order)
