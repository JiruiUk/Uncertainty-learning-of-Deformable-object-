"""Training-only conditional likelihood for reaction force and realized indentation.

The caller supplies one complete training split and its four inner-fold labels.
At time t the extra observation has mean a_t + b_t s + B_t Z_{1:t}.
Whitening is applied to the requested *marginal* channels in chronological order.
"""

import numpy as np
from scipy.linalg import cholesky, solve, solve_triangular


T, NZ, NY = 12, 16, 4
GRID = np.array([0.001, 0.01, 0.1, 1.0, 10.0])


def _observations(Z, Y):
    z, y = np.asarray(Z, dtype=float), np.asarray(Y, dtype=float)
    if (z.ndim != 3 or z.shape[2] != NZ or not 1 <= z.shape[1] <= T or
            y.shape != (*z.shape[:2], NY) or z.shape[0] == 0):
        raise ValueError("Expected aligned observations (n,t,16) and (n,t,4)")
    if not np.isfinite(z).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite observations")
    return z.reshape(len(z), -1), y.reshape(len(y), -1)


def _coefficients(z, y, s, grid):
    """Profile out the intercept and scale before solving each ridge problem."""
    n = len(z)
    mz, my, ms = z.mean(0), y.mean(0), s.mean()
    sd = z.std(0)
    # Constant predictors have zero centered values and a zero ridge coefficient.
    sd[sd == 0] = 1.
    u, v, r = (z - mz) / sd, y - my, s - ms
    if not r @ r > 0:
        raise ValueError("Scale is constant in a training split")
    zu, yv = (r @ u) / (r @ r), (r @ v) / (r @ r)
    u -= r[:, None] * zu
    v -= r[:, None] * yv
    gram = (u.T @ u) / n
    rhs = (u.T @ v) / n
    for lam in grid:
        # Each leading submatrix corresponds to one causal action prefix.
        system = gram + lam * np.eye(T * NZ)
        W = np.zeros((T * NY, T * NZ))
        for t in range(T):
            end = (t + 1) * NZ
            j = slice(t * NY, (t + 1) * NY)
            W[j, :end] = solve(system[:end, :end], rhs[:end, j],
                               assume_a='pos', check_finite=False).T
        b = yv - W @ zu
        B = W / sd
        a = my - b * ms - B @ mz
        yield a, b, B


def _oas(res):
    """Original OAS trace formula on the residual correlation, in physical units."""
    n, p = res.shape
    r = res - res.mean(0)
    rms = np.sqrt(np.mean(r**2, axis=0))
    if not np.all(rms > 0):
        raise ValueError("Degenerate calibration residual variance")
    scaled = r / rms
    R = (scaled.T @ scaled) / n
    tr, tr2 = np.trace(R), np.square(R).sum()
    top = (1. - 2. / p) * tr2 + tr**2
    bottom = (n + 1. - 2. / p) * (tr2 - tr**2 / p)
    alpha = float(top / bottom) if bottom > top else 1.
    C = ((1. - alpha) * R + alpha * np.eye(p)) * np.outer(rms, rms)
    return C, alpha


def fit(Z, Y, s, groups):
    """Fit a single regularizer and full cross-contact noise law on training rows."""
    z, y = _observations(Z, Y)
    s, groups = np.asarray(s, dtype=float), np.asarray(groups)
    n = len(z)
    if (z.shape[1] != T * NZ or s.shape != (n,) or not np.isfinite(s).all() or
            groups.shape != (n,) or groups.dtype.kind not in 'iu' or
            len(np.unique(groups)) != 4):
        raise ValueError("Use complete paths, one scalar per object and four integer folds")
    holdout = np.empty((len(GRID), n, T * NY))
    losses = np.zeros(len(GRID))
    for label in np.unique(groups):
        test = groups == label
        train = ~test
        var = y[train].var(0)
        if not np.all(var > 0):
            raise ValueError("Constant measurement coordinate in a fit fold")
        params = _coefficients(z[train], y[train], s[train], GRID)
        for j, (a, b, B) in enumerate(params):
            residual = y[test] - (a + s[test, None] * b + z[test] @ B.T)
            holdout[j, test] = residual
            losses[j] += np.sum(residual**2 / var)
    choice = int(np.argmin(losses))
    ridge = float(GRID[choice])
    residual = holdout[choice].copy()
    C, alpha = _oas(residual)
    a, b, B = next(_coefficients(z, y, s, [ridge]))
    return dict(a=a.reshape(T, NY), b=b.reshape(T, NY), B=B,
                C=C, shrinkage=alpha, cal_res=residual,
                cal_res_mean=residual.mean(0), ridge=ridge,
                ridge_scores=losses / y.size)


def transform(model, Z, Y, columns):
    """Give y* and b* for the extra likelihood exp(-||y* - b* s||² / 2).

    Can consume any observed prefix. Cholesky conditioning uses past observations
    of selected channels only, including for the force and travel ablations.
    """
    z, y = _observations(Z, Y)
    t = y.shape[1] // NY
    cols = np.asarray(columns)
    if (cols.ndim != 1 or cols.dtype.kind not in 'iu' or cols.size == 0 or
            len(np.unique(cols)) != cols.size or np.any(cols >= NY) or np.any(cols < 0)):
        raise ValueError("Expected distinct indices in 0..3")
    idx = (NY * np.arange(t)[:, None] + cols).ravel()
    a = model['a'].ravel()[idx]
    b = model['b'].ravel()[idx]
    B = model['B'][idx, :z.shape[1]]
    L = cholesky(model['C'][np.ix_(idx, idx)], lower=True)
    obs = y[:, idx] - a - z @ B.T
    white_y = solve_triangular(L, obs.T, lower=True).T
    white_b = solve_triangular(L, b, lower=True)
    return white_y.reshape(len(y), t, len(cols)), white_b.reshape(t, len(cols))
