"""Whitening and orthogonal decomposition on aligned surface tracks."""
import hashlib
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist
SEED = 20122901

def _ols(B):
    return np.linalg.solve(B.T @ B, B.T)


def _noise_map(W, L):
    """W (L ⊗ I_xy) without forming the Kronecker product."""
    return (L.T @ W.T.reshape(len(L), 32)).reshape(2*len(L), 16).T


def _action(a, y, valid, ix, B, points, nominal, expected):
    """Each y row contains nominal tracks in interleaved x,y pixel units."""
    y = np.asarray(y, dtype=np.float64)
    n, k = len(y), len(ix)
    if (y.shape != (n,2*k) or valid.shape != (n,k) or valid.dtype != bool or
            B.shape != (2*k,16) or points.shape != (720,3) or ix.shape != (k,) or
            ix.dtype.kind not in 'iu' or not np.all((ix>=0)&(ix<1440)) or
            len(np.unique(ix)) != k or nominal.shape != (16,16) or expected.shape != (n,16)):
        raise ValueError('Invalid sensor geometry')
    minimum = float(valid.mean(1).min())
    if minimum < .85:
        raise ValueError('Original visibility guard failed')
    shared = valid.all(0)
    rows = shared.repeat(2)
    m = int(shared.sum())
    if 2*m < 16 or np.linalg.matrix_rank(B[rows]) != 16:
        raise ValueError('Insufficient common basis rank')

    # Reproduce the old clean 16D readout before restricting both arms.
    own = np.stack([_ols(B[use]) @ row[use] for row,use in zip(y, valid.repeat(2,1))])
    err = float(np.abs(own-expected).max())
    if not err <= 1e-6:
        raise ValueError(f'Unexpected own-mask difference for action {a}: {err}')
    view, node = divmod(ix, 720)
    d2 = cdist(points[node], points[node], 'sqeuclidean')
    C = .35**2 * (.8*np.eye(k)+.2*np.exp(-d2/.0002)*(view[:,None] == view))
    root0 = _noise_map(_ols(B), cholesky(C, lower=True))
    nominal_err = float(np.abs(root0 @ root0.T - nominal).max())
    if not nominal_err <= 1e-9:
        raise ValueError('Mismatch in nominal camera covariance')

    L = cholesky(C[np.ix_(shared,shared)], lower=True)
    Y = y[:,rows]
    Y -= Y.mean(0)
    full = solve_triangular(L, Y.T.reshape(m, 2*n), lower=True).reshape(2*m,n).T
    W = _ols(B[rows])
    root = _noise_map(W, L)
    R = root @ root.T
    L16 = cholesky(R, lower=True)
    z = solve_triangular(L16, W @ Y.T, lower=True).T
    T = solve_triangular(L16, root, lower=True)
    orth_err = float(np.abs(T @ T.T - np.eye(16)).max())
    map_err = float(np.abs(full @ T.T - z).max())
    if not (orth_err <= 1e-9 and map_err <= 1e-8):
        raise ValueError('Whitened projection check failed')
    rng = np.random.default_rng([SEED,int(a)])
    Q = np.linalg.qr(rng.standard_normal((2*m,16)), mode='reduced')[0]
    random = full @ Q
    dense, small = full @ full.T, z @ z.T
    gram = np.stack([dense, small, dense-small, random @ random.T])
    if not np.isfinite(gram).all():
        raise ValueError('Nonfinite Gram matrices')
    info = dict(action=int(a), objects=n, nominal_tracks=k, common_tracks=m,
                common_fraction=m/k, min_own_fraction=minimum, dense_dim=2*m,
                common_index_sha256=hashlib.sha256(ix[shared].astype('<i8').tobytes()).hexdigest(),
                own_max_abs=err, nominal_cov_max_abs=nominal_err,
                common_cov_relative=float(np.linalg.norm(R-nominal)/np.linalg.norm(nominal)),
                orthogonality_max_abs=orth_err, nested_readout_max_abs=map_err)
    return gram, info
