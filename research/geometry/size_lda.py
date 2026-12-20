"""Six-fold single-object LDA for dense surfaces and 16-coefficient observations.
Scores are log-likelihood ratios for the compact versus wide template with equal priors.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.linalg import cholesky, solve, solve_triangular
from scipy.spatial.distance import cdist

PREFIXES = (1, 3, 6, 12)


def endpoint_slots(order):
    if (order.ndim != 2 or order.shape[1] != 6 or order.dtype.kind not in 'iu'
            or not np.all(np.sort(order, axis=1) == np.arange(6))):
        raise ValueError('Invalid canonical-to-recorded slot permutation')
    return order[:, [[0, 3], [1, 4]]]


def _block(y, visible, sensor, held):
    """Pool training means, impute missing entries, whiten by nominal sensor.

    Sensor covariance is sensor ⊗ I_axes, with axes = 1 for Z and 2 for xy.
    The pooled mean is also the equal-prior class midpoint after imputation.
    """
    counts = visible[~held].sum(axis=(0, 1, 2))
    keep = counts > 0
    if not keep.any():
        raise ValueError('No training observations for an action')
    mask = visible[..., keep]
    p = y[..., keep, :]
    pooled = np.where(mask[~held, ..., None], p[~held], 0.).sum((0, 1, 2))
    pooled /= counts[keep, None]
    x = np.where(mask[..., None], p - pooled, 0.)
    L = cholesky(sensor[np.ix_(keep, keep)], lower=True)
    n, axes = x.shape[-2:]
    # A separate triangular solve per sensor block suffices for both axes.
    rhs = x.reshape(-1, n, axes).transpose(1, 0, 2).reshape(n, -1)
    z = solve_triangular(L, rhs, lower=True)
    z = z.reshape(n, -1, axes).transpose(1, 0, 2).reshape(*x.shape[:3], n*axes)
    train = z[~held]
    mu = train.mean((0, 2))
    residual = (train - mu[None, :, None]).reshape(-1, n*axes)
    test = z[held].reshape(-1, n*axes) - mu.mean(0)
    return residual, mu[0] - mu[1], test, mask[held].reshape(-1, n), L


def _project(w, mask, L):
    """Sensor variance of a score, restricting noise to visible test entries."""
    if mask.all():
        return np.full(len(mask), w @ w)
    raw = solve_triangular(L, w.reshape(len(L), -1), lower=True, trans='T')
    # || L^T M L^(-T) w ||^2 separately for each visible mask M.
    weighted = (mask[:, :, None] * raw).transpose(0, 2, 1) @ L
    return np.square(weighted).sum((1, 2))


def _fold(views, held, prefixes):
    n = 4*int((~held).sum())
    gram = (n-2)*np.eye(n)
    rhs = np.zeros(n)
    blocks = []
    margins, scales = [], []
    for k, view in enumerate(views, start=1):
        block = _block(*view, held)
        r, gap = block[:2]
        blocks.append(block)
        gram += r @ r.T
        rhs += r @ gap
        if k not in prefixes:
            continue
        # Woodbury for w = (I + D^T D / (n-2))^-1 delta with D concatenated
        # across contacts, retaining all empirical cross-contact correlations.
        beta = solve(gram, rhs, assume_a='pos')
        margin, variance = np.zeros((2, 4*int(held.sum())))
        for d, delta, test, mask, L in blocks:
            w = delta - beta @ d
            margin += test @ w
            variance += _project(w, mask, L)
        margins.append(margin.reshape(-1, 2, 2))
        scales.append(np.sqrt(variance).reshape(-1, 2, 2))
        if k == prefixes[-1]:
            break
    return np.stack(margins, axis=-1), np.stack(scales, axis=-1)


def crossfit(views, folds, prefixes=PREFIXES, workers=1):
    """Decode repeated endpoints over folds with no shared backgrounds."""
    if (folds.ndim != 1 or np.unique(folds).size < 2 or workers < 1
            or not len(prefixes) or not 1 <= prefixes[0] <= prefixes[-1] <= len(views)
            or np.any(np.diff(prefixes) <= 0)):
        raise ValueError('Invalid folds, workers or prefixes')
    for y, v, cov in views:
        if (y.ndim != 5 or y.shape[:3] != (len(folds), 2, 2)
                or v.shape != y.shape[:-1] or v.dtype != bool
                or cov.shape != (y.shape[-2],)*2):
            raise ValueError('Unexpected camera layout')
    margins, scales = np.full((2, len(folds), 2, 2, len(prefixes)), np.nan)
    masks = [folds == f for f in np.unique(folds)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(lambda h: _fold(views, h, prefixes), masks)
        for held, (margin, scale) in zip(masks, results):
            margins[held], scales[held] = margin, scale
    if not (np.isfinite(margins).all() and np.isfinite(scales).all()):
        raise ValueError('Non-finite predictions')
    return margins, scales
