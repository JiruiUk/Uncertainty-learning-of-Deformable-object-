"""Exact binary response likelihoods for the opt-in background study.

For one contact prefix the caller supplies already centered observations.
Subtract mu + H b for known background and mu alone for unknown background.
The latter integrates b under the three-component Gaussian mixture. No
background is estimated here and no depth label enters the primary odds.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, softmax


_BLOCK = 4096


def _component(S, weight):
    """Row whitener and log density constant, dropping the common 2 pi."""
    L = cholesky(S,lower=True)
    W = solve_triangular(L,np.eye(len(L)),lower=True).T
    return W, np.log(weight) - np.log(L.diagonal()).sum()


class Law:
    """Precompute known and marginalized Gaussian factors for one prefix.

    C is the full joint observation covariance (M,M), including sensor noise
    once. H has shape (M,P). precision holds three (P,P) background precisions
    and jp holds their prior probabilities. All calculations use float64.
    """
    def __init__(self,C,H,precision,jp):
        C,H,P,pi = (np.asarray(v,dtype=np.float64) for v in (C,H,precision,jp))
        if (H.ndim != 2 or min(H.shape)<1 or C.shape != (len(H),len(H))
                or P.shape != (3,H.shape[1],H.shape[1]) or pi.shape != (3,)
                or not np.isfinite(H).all() or not np.all(pi>0.)
                or not np.isclose(pi.sum(),1.) or not np.allclose(C,C.T)
                or not np.allclose(P,P.transpose(0,2,1))):
            raise ValueError('Invalid observation design or background mixture')
        self.m = len(H)
        self._known = [_component(C,1.)]
        self._unknown = []
        # Match scale_pair_analysis.nuisance. The archived, ill-conditioned
        # precision matrices have slightly different upper and lower triangles.
        # A triangular Cholesky of P discards the upper one before inversion.
        for cov,weight in zip(np.linalg.inv(P),pi):
            self._unknown.append(_component(C+H@cov@H.T,weight))

    def evaluate(self,y,g,depth_index,known):
        """Return log odds A/B and class-specific chi-square per dimension.

        y has shape (N,M), g (3,2,M) in depth then A/B order. depth_index
        has N integers in 0..2. Both output arrays are (N,2). Odds columns
        are equal-prior hidden depth and given depth. Chi-square columns
        are A and B at the supplied depth. For unknown background, each
        class uses its own posterior weights over the Gaussian components.
        """
        y,g,d = np.asarray(y),np.asarray(g,dtype=np.float64),np.asarray(depth_index)
        if (y.ndim != 2 or y.shape[1] != self.m or g.shape != (3,2,self.m)
                or d.shape != (len(y),) or d.dtype.kind not in 'iu'
                or np.any(d<0) or np.any(d>2) or not np.isfinite(g).all()
                or not isinstance(known,(bool,np.bool_))):
            raise ValueError('Invalid centered observations, responses, depth indices or background flag')
        components = self._known if known else self._unknown
        candidates = [g.reshape(6,self.m) @ W for W,_ in components]
        offsets = np.array([offset for _,offset in components])
        odds = np.empty((len(y),2))
        chi = np.empty_like(odds)
        for start in range(0,len(y),_BLOCK):
            sl = slice(start,start+_BLOCK)
            batch = np.asarray(y[sl],dtype=np.float64)
            if not np.isfinite(batch).all():
                raise ValueError('Nonfinite observation')
            n = len(batch)
            q = np.empty((n,3,2,len(components)))
            for j,(W,_) in enumerate(components):
                # Whiten each row once per component, not once per candidate.
                dist = cdist(batch@W,candidates[j],metric='sqeuclidean')
                q[...,j] = dist.reshape(n,3,2)
            logits = offsets - .5*q
            # Equal weights 1/3 for the three depths cancel from the odds.
            marginal = logsumexp(logits,axis=(1,3))
            odds[sl,0] = marginal[:,0]-marginal[:,1]
            given = (np.arange(n),d[sl])
            conditional = logits[given]
            if known:
                logp = conditional[...,0]
                chi[sl] = q[given][...,0] / self.m
            else:
                logp = logsumexp(conditional,axis=-1)
                chi[sl] = (softmax(conditional,axis=-1)*q[given]).sum(-1) / self.m
            odds[sl,1] = logp[:,0]-logp[:,1]
        if not np.isfinite(odds).all() or not np.isfinite(chi).all():
            raise FloatingPointError('Nonfinite likelihood diagnostics')
        return odds,chi
