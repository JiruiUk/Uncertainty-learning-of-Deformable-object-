"""Common-mask pixel diagnostics for a set of materials at one fixed action."""
import numpy as np
from scipy.linalg import cholesky, solve, solve_triangular
from scipy.spatial.distance import cdist


def _audit(y, v, b, pts, ix):
    """Independent OLS and per-camera precision solves in native coordinates."""
    camera, node = divmod(ix, 720)
    visible = v[:, camera, node]
    pixels = y[:, camera, node].reshape(len(y), -1)
    own = np.stack([np.linalg.lstsq(b[s], r[s], rcond=None)[0]
                    for r, s in zip(pixels, visible.repeat(2, axis=1))])
    shared = visible.all(0)
    rows = shared.repeat(2)
    w = np.linalg.pinv(b[rows])
    coeff = pixels[:, rows] @ w.T
    gram = np.zeros((len(y), len(y)))
    cov = np.zeros((16, 16))
    for view in (0, 1):
        cols = np.flatnonzero(camera[shared] == view)
        if not cols.size:
            continue
        idx = node[shared][cols]
        p = pts[idx]
        dist2 = np.square(p[:, None] - p[None]).sum(axis=-1)
        noise = .35**2 * (.8*np.eye(len(idx)) + .2*np.exp(-dist2/.0002))
        z = y[:, view, idx] - y[0, view, idx]
        rhs = z.transpose(1, 2, 0).reshape(len(idx), -1)
        prec = solve(noise, rhs, assume_a='pos').reshape(len(idx), 2, len(y))
        gram += np.einsum('inj,njk->ik', z, prec)
        for axis in (0, 1):
            wc = w[:, 2*cols+axis]
            cov += wc @ noise @ wc.T
    return coeff, own, cov, gram


def measure(y, v, B, pts, ix):
    """Use the intersection across all arms. The metric is for one camera readout.

    `ix` indexes the nominal visible subset in flattened (view, node) order.
    Each basis row pair represents xy at one nominal pixel. Coordinates are in m.
    """
    y, B, pts = (np.asarray(a, dtype=float) for a in (y, B, pts))
    v = np.asarray(v, dtype=bool)
    ix = np.asarray(ix)
    if (y.ndim != 4 or y.shape[1:] != (2, 720, 2) or len(y) < 2
            or v.shape != y.shape[:-1] or pts.shape != (720, 3)
            or ix.ndim != 1 or ix.dtype.kind not in 'iu'
            or np.any(ix < 0) or np.any(ix >= 1440) or np.unique(ix).size != ix.size
            or B.shape != (2*ix.size, 16)):
        raise ValueError('Invalid pixel, basis or camera dimensions')
    ix = ix.astype(np.intp, copy=False)
    k = len(y)
    sel = v.reshape(k, -1)[:, ix]
    shared = sel.all(axis=0)
    rows = shared.repeat(2)
    design = B[rows]
    px = y.reshape(k, -1, 2)[:, ix].reshape(k, -1)
    masks = sel.repeat(2, axis=1)
    if not (np.isfinite(px[masks]).all() and np.isfinite(B).all() and np.isfinite(pts).all()):
        raise ValueError('Nonfinite nominal sensor inputs')
    if len(design) < 16 or np.linalg.matrix_rank(design) != 16:
        raise ValueError('Common pixels cannot support the 16-dimensional readout')

    # Preserve ordinary least squares even though camera errors are correlated.
    def ols(b):
        return np.linalg.solve(b.T @ b, b.T)

    W = ols(design)
    np.testing.assert_allclose(W @ design, np.eye(16), atol=1e-9)
    coeff = px[:, rows] @ W.T
    own = np.stack([ols(B[s]) @ r[s] for r, s in zip(px, masks)])

    camera, node = divmod(ix[shared], 720)
    n = len(node)
    dist2 = cdist(pts[node], pts[node], 'sqeuclidean')
    corr = np.exp(-dist2/(2*.010**2)) * (camera[:, None] == camera)
    L = cholesky(.35**2 * (.8*np.eye(n) + .2*corr), lower=True)
    # The full covariance is (L L^T) ⊗ I_xy. Apply it without expanding xy.
    d = px[:, rows] - px[0, rows]
    white = solve_triangular(L, d.T.reshape(n, 2*k), lower=True).reshape(2*n, k)
    gram = white.T @ white
    root = (L.T @ W.T.reshape(n, 32)).reshape(2*n, 16)
    R = root.T @ root

    audit = 0.
    for got, ref in zip((coeff, own, R, gram), _audit(y, v, B, pts, ix)):
        np.testing.assert_allclose(got, ref, atol=1e-9, rtol=1e-9)
        audit = max(audit, float(np.abs(got-ref).max()))
    return dict(coeff=coeff, own=own, R=R, gram=gram,
                keep=float(shared.mean()), audit=audit)
