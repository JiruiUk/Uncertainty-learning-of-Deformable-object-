"""Opt-in pairwise placement diagnostics. All models are supplied by the caller."""
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.special import logsumexp, ndtr


def _unknown(y, predicted, H, C, B, pi, noise):
    """Equal prior on the two placements, independent Gaussian-mixture background.

    Returns accuracy per true placement, in order 1 then 0. Each column of
    noise is an actual camera-noise draw reused for both alternatives.
    """
    # Rows index the two actual signals, columns the two proposed signals.
    diffs = (y[:, None, :] - predicted[None, :, :]).reshape(4, -1).T
    obs = np.column_stack((diffs, noise))
    ll = np.empty((len(pi), 4, noise.shape[1]))
    for j, (cov, weight) in enumerate(zip(B, pi)):
        K = C + (H @ cov) @ H.T
        L = cholesky((K+K.T)*.5, lower=True)
        W = solve_triangular(L, obs, lower=True, check_finite=False)
        u, v = W[:, :4], W[:, 4:]
        # Noise energy depends on the mixture component. Keep it in the
        # logsumexp even though the two candidates see identical noise.
        a = np.einsum('ij,ij->j',u,u)
        b = np.einsum('ij,ij->j',v,v)
        ll[j] = np.log(weight)-np.log(L.diagonal()).sum()-.5*(a[:,None]+b)-(u.T @ v)
    marginal = logsumexp(ll, axis=0)
    margin = marginal[[0,3]]-marginal[[1,2]]
    return .5+.5*np.sign(margin).mean(1)


def one(y1, y0, m1, m0, b, H, mu, C, R, B, pi, full_sq, noise):
    """One pair, one fixed path. C already includes deployed camera covariance.

    Distances are single-observation d-prime values, conditional on this
    background. Only the decision rule varies. Measurement noise always
    uses the actual restricted OLS covariance R, including for C weights.
    The unknown-background rule integrates the original background mixture
    and is evaluated on the supplied (shared, antithetic) noise draws.
    """
    y1,y0,m1,m0,b,H,mu,C,R,B,pi,noise = [
        np.asarray(a, dtype=float) for a in (y1,y0,m1,m0,b,H,mu,C,R,B,pi,noise)]
    n,p = H.shape
    assert y1.shape == y0.shape == mu.shape == (n,)
    assert m1.shape == m0.shape == b.shape == (p,)
    assert C.shape == R.shape == (n,n)
    assert B.shape == (3,p,p) and pi.shape == (3,)
    assert np.all(pi>0) and np.isclose(pi.sum(),1.)
    assert noise.shape == (n,512) and np.isfinite(noise).all()
    assert np.isfinite(full_sq) and full_sq>=0
    d = y1-y0
    q = H @ (m1-m0)
    full_d = np.sqrt(full_sq)
    L = cholesky(R,lower=True)
    u, v = solve_triangular(L, np.column_stack((d,q)), lower=True).T
    ols_sq = u@u
    ols_d = np.sqrt(ols_sq)
    q_zero = not np.any(q)
    if q_zero:
        hr_d = hc_d = mid_shift = 0.
        unknown_1 = unknown_0 = .5
    else:
        hr_d = (v@u)/np.linalg.norm(v)
        a = cho_solve((cholesky(C,lower=True),True), q)
        a /= np.linalg.norm(L.T @ a)
        hc_d = a @ d
        mid_shift = a @ (.5*(y1+y0) - mu - H @ (b+.5*(m1+m0)))
        unknown_1,unknown_0 = _unknown(np.stack((y1,y0))-mu,
                                        np.stack((m1,m0))@H.T,H,C,B,pi,noise)
    full_acc = ndtr(.5*full_d)
    ols_acc = ndtr(.5*ols_d)
    hr_acc = ndtr(.5*hr_d)
    hc_acc = ndtr(.5*hc_d)
    known_acc = .5*(ndtr(.5*hc_d+mid_shift)+ndtr(.5*hc_d-mid_shift))
    unknown_acc = .5*(unknown_1+unknown_0)

    def retained(gap, reference):
        # A reversed direction is not allowed to recover by swapping labels.
        return max(0.,gap)**2/reference if reference>0 else 0.

    out = dict(full_d=full_d,ols_d=ols_d,hr_d=hr_d,hc_d=hc_d,
               full_acc=full_acc,ols_acc=ols_acc,hr_acc=hr_acc,hc_acc=hc_acc,
               known_acc=known_acc,unknown_acc=unknown_acc,
               ols_ret=retained(ols_d,full_sq),hr_ret=retained(hr_d,full_sq),
               hc_ret=retained(hc_d,full_sq),hr_ols_ret=retained(hr_d,ols_sq),
               hc_ols_ret=retained(hc_d,ols_sq),mid_shift=mid_shift,
               unknown_1=unknown_1,unknown_0=unknown_0,q_zero=q_zero,
               loss_ols=full_acc-ols_acc,loss_hr=ols_acc-hr_acc,
               loss_hc=hr_acc-hc_acc,loss_mid=hc_acc-known_acc,
               loss_bg=known_acc-unknown_acc,loss_total=full_acc-unknown_acc)
    assert np.isfinite(list(out.values())).all()
    return {k:float(value) for k,value in out.items()}
