"""Local sensitivity correction, with explicit array inputs."""
import numpy as np
from .blind_contact import DEEP

GRID=(.01,.03,.1,.3,1.,3.,10.,30.)


def local(x,y,grid):
    """Regress after removing two nuisance columns. The output annihilates constants."""
    c=np.column_stack([np.ones(len(x)),x.mean(1)])
    assert np.linalg.matrix_rank(c)==2
    Q=np.linalg.qr(c,mode='reduced')[0]
    X,Y=[v-Q@(Q.T@v) for v in (x,y)]
    S=X.T@X/len(x)
    R=X.T@Y/len(x)
    H=np.stack([np.linalg.solve(S+lam*np.eye(len(S)),R).T for lam in grid])
    H-=H.mean(2,keepdims=True)
    assert np.isfinite(H).all() and abs(H.sum(2)).max()<1e-11
    return H


def fit_grid(x,rows,grid):
    fits=np.zeros((len(grid),150,16,216))
    bucket={int(a):[] for a in DEEP}
    for i,(act,e) in enumerate(rows):
        assert len(act)==len(e)==len(set(act))
        for a,r in zip(act,e):
            bucket[int(a)].append((i,r))
    for a,lst in bucket.items():
        idx,y=zip(*lst)
        fits[:,a]=local(x[list(idx)],np.stack(y),grid)
    return fits,[len(v) for v in bucket.values()]


def white(w):
    return np.linalg.inv(np.linalg.cholesky(w.D+w.F@w.F.transpose(0,2,1)+w.R))


def fit(w, X, p, paths, e):
    """Refit after the original 224-object validation split.

    X is [1976,216] and p holds one (action IDs, residual matrix) per object.
    paths and e are the held-out 12-press trajectories and residuals.
    """
    assert X.shape == (1976,216) and len(p) == len(X)
    keep=np.r_[0:1240,1464:1976]
    grid,n0=fit_grid(X[keep],[p[i] for i in keep],GRID)
    L=white(w)[paths]
    def mse(err):
        return float(np.mean((L@err[...,None])**2))
    metrics=[mse(e-np.einsum('npij,nj->npi',h[paths],X[1240:1464])) for h in grid]
    chosen=GRID[np.argmin(metrics)]
    (delta,),counts=fit_grid(X,p,[chosen])
    H=w.H+delta
    np.testing.assert_allclose(H.sum(-1),w.H.sum(-1),rtol=0,atol=1e-11)
    np.testing.assert_array_equal(H[np.arange(150)%6<3],w.H[np.arange(150)%6<3])
    return H, dict(grid=GRID, chosen=chosen, old=mse(e), scores=metrics, counts=counts)
