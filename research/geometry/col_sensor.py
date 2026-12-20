"""Matched readout of one action on four material corners, each repeated twice.

Only the nominal tracks visible across the entire block are used. Centering
across rows preserves every zero-sum contrast. No camera noise is sampled.
"""
import hashlib

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist


def _ols(B):
    return np.linalg.solve(B.T @ B, B.T)


def _map(W,L):
    """OLS applied to a pixel noise root L ⊗ I₂ in interleaved xy order."""
    n = len(L)
    return (L.T @ W.T.reshape(n,32)).reshape(2*n,16).T


def gram(y,vis,points,ix,B,nominal):
    """Return two centered 8×8 Gram matrices and a JSON-compatible audit.

    Input displacements are in pixels, surface points in metres. Rows of
    each matrix retain input order. G[0] uses the full camera precision,
    G[1] uses the frozen OLS readout and propagated sensor precision.
    """
    y,points,B,nominal = (np.asarray(a,dtype=np.float64) for a in (y,points,B,nominal))
    vis,ix = np.asarray(vis),np.asarray(ix)
    n = ix.size
    if (y.shape!=(8,2,720,2) or vis.shape!=(8,2,720) or vis.dtype!=bool
            or points.shape!=(720,3) or B.shape!=(2*n,16) or nominal.shape!=(16,16)
            or ix.shape!=(n,) or n<8 or ix.dtype.kind not in 'iu'
            or np.unique(ix).size!=n or ix.max()>=1440 or ix.min()<0
            or not all(np.isfinite(a).all() for a in (points,B,nominal,y))):
        raise ValueError('Invalid eight-record sensor block or geometry')
    ix = ix.astype(np.intp,copy=False)
    valid = vis.reshape(8,-1)[:,ix]
    minimum = float(valid.mean(1).min())
    if minimum<.85:
        raise ValueError('Original visibility guard failed')
    shared = valid.all(0)
    m = int(shared.sum())
    rows = shared.repeat(2)
    if m<8 or np.linalg.matrix_rank(B[rows])!=16:
        raise ValueError('Common sensor basis lacks rank 16')

    # The frozen camera covariance has independent views and axes.
    view,node = divmod(ix,720)
    d2 = cdist(points[node],points[node],'sqeuclidean')
    C = .35**2*(.8*np.eye(n)+.2*np.exp(-d2/.0002)*(view[:,None]==view))
    L0 = cholesky(C,lower=True)
    W0 = _ols(B)
    root0 = _map(W0,L0)
    nominal_err = float(np.abs(root0@root0.T-nominal).max())
    if not nominal_err<=1e-9:
        raise ValueError('Mismatch in nominal camera covariance')
    if m==n:
        L,W,root = L0,W0,root0
    else:
        L = cholesky(C[np.ix_(shared,shared)],lower=True)
        W = _ols(B[rows])
        root = _map(W,L)
    Y = y.reshape(8,-1,2)[:,ix[shared]].reshape(8,2*m)
    Y = Y-Y.mean(0)
    dense = solve_triangular(L,Y.T.reshape(m,16),lower=True).reshape(2*m,8).T
    R = root@root.T
    L16 = cholesky(R,lower=True)
    z = solve_triangular(L16,W@Y.T,lower=True).T
    T = solve_triangular(L16,root,lower=True)
    orth = float(np.abs(T@T.T-np.eye(16)).max())
    nested = float(np.abs(dense@T.T-z).max())
    if not (orth<=1e-9 and nested<=1e-8):
        raise ValueError('Whitened readouts are not nested')
    G = np.stack([dense@dense.T,z@z.T])
    if not np.isfinite(G).all():
        raise ValueError('Nonfinite centered Gram matrix')
    residual_min = float(np.linalg.eigvalsh(G[0]-G[1])[0])
    if residual_min < -1e-9*(1+np.abs(G[0]).max()):
        raise ValueError('Residual Gram matrix violates positive semidefiniteness')
    audit = dict(nominal_tracks=n,common_tracks=m,common_fraction=m/n,
                 min_own_fraction=minimum,dense_dim=2*m,frozen_dim=16,
                 common_index_sha256=hashlib.sha256(ix[shared].astype('<i8').tobytes()).hexdigest(),
                 nominal_cov_max_abs=nominal_err,orthogonality_max_abs=orth,
                 nested_readout_max_abs=nested,residual_min_eigenvalue=residual_min)
    return G,audit
