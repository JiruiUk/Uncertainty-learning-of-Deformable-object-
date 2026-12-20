"""Frozen paired Newton diagnostics. The only learned models fit training folds."""
from types import SimpleNamespace
import numpy as np
from scipy.linalg import block_diag
from scipy.special import logsumexp, ndtr
from .. import blind_contact as bc

STEPS = np.array([1, 3, 6, 12])
METHODS = ('frozen', 'center_H', 'secant', 'quadratic')
DEPTH = (0, 10, 20)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return SimpleNamespace(**{k:z[k] for k in z.files})


def canonical(a, slots):
    return a[np.arange(len(slots))[:,None,None], np.arange(a.shape[1])[None,:,None], slots[:,None,:]]


def dot(u, v):
    return (u*v).sum(-1)


def signal(panel, measure, H, steps=STEPS):
    """Cross independently simulated replicates. A single common mask per group and press."""
    slots = panel.slot_order
    x = panel.x[np.arange(len(slots))[:,None], slots]
    np.testing.assert_array_equal(x[:,:3], x[:,3:])
    np.testing.assert_allclose(x[:,2], (x[:,0]+x[:,1])/2)
    q = np.einsum('tdv,gv->gtd',H,x[:,0]-x[:,1])
    dense = {}
    contrast = np.array([[1,-1,0,0,0,0],[0,0,0,1,-1,0],
                         [-.5,-.5,1,0,0,0],[0,0,0,-.5,-.5,1]])
    weights = contrast[:,np.argsort(slots)].transpose(1,0,2)
    coef = np.einsum('gij,gtjd->gtid', weights, measure.coeff)
    # Camera covariance scales the units, simulator-repeat variation is measured separately.
    whitened = np.linalg.solve(np.linalg.cholesky(measure.R),
                               np.concatenate([coef,q[:,:,None,:]],axis=2).swapaxes(2,3)).swapaxes(2,3)
    grams = dict(dense=weights[:,None] @ measure.gram @ weights[:,None].swapaxes(-1,-2),
                 z=whitened @ whitened.swapaxes(-1,-2))
    for name, products in grams.items():
        G = products.cumsum(axis=1)[:,steps-1]
        for key, r in (('d',0),('c',2)):
            raw = .5*(G[:,:,r,r]+G[:,:,r+1,r+1])
            cross = G[:,:,r,r+1]
            assert np.min(raw-cross)>-1e-6
            dense[f'{name}_{key}'] = cross
            dense[f'{name}_{key}_floor'] = raw-cross
            dense[f'{name}_{key}_raw'] = raw
    v1,v2,norm = G[:,:,0,4],G[:,:,1,4],G[:,:,4,4]
    assert np.min(norm)>0
    dense.update(h_energy=norm, along=(v1+v2)/2, retained=(v1*v2)/norm,
                 mismatch=dense['z_d']-v1-v2+norm)
    return dense


def cdf(m, sd):
    assert (sd>=0).all()
    return np.where(sd>0, ndtr(m/np.where(sd>0, sd, 1)), .5+.5*np.sign(m))


def lda_metrics(m, sd):
    # m is one unseen individual's signed score for class A vs B.
    a = cdf(m*np.array([1.,-1.])[None,:,None,None],sd).mean(2)
    # A positive and a negative get independent camera noise even in a matched pair.
    gap = m[:,None,0,:,None,:]-m[None,:,1,None,:,:]
    err = np.hypot(sd[:,None,0,:,None,:], sd[None,:,1,None,:,:])
    return a, cdf(gap,err).mean((2,3))


def forward_templates(train, depths, mu, effect):
    """Means [method, depth, endpoint, channel]. Inputs are training rows only.

    At t = +/-1 the four means are mu + H increment, M +/- q/2,
    M +/- d_train/2, and M +/- d_train/2 + ((A+B)/2 - M)_train.
    The last two models have identical A-minus-B signals.
    """
    y = np.stack([train[depths == depth].mean(axis=(0,2)) for depth in DEPTH])
    mid = y[:,2:3]
    h = effect-effect.mean(1,keepdims=True)
    ep = y[:,:2]
    return np.stack((mu+effect, mid+h, mid+(ep-ep.mean(1,keepdims=True)), ep))


def score_samples(samples, templates, mix):
    """Marginalize depth and Gaussian background component for each test row."""
    out = np.full(templates.shape[:-1]+(len(samples),), -np.inf)
    means = templates.reshape(-1,templates.shape[-1])
    for W, alpha in mix:
        u = samples @ W
        v = means @ W
        logp = (alpha - .5*dot(v,v)[:,None] - .5*dot(u,u)[None,:] + v@u.T)
        out = np.logaddexp(out, logp.reshape(out.shape))
    L = logsumexp(out,axis=1)
    return L[:,0,:] - L[:,1,:]


def nuisance(H,C,prior):
    weights = []
    for cov, p in zip(np.linalg.inv(prior.precision),prior.jp):
        S = C + H@cov@H.T
        L = np.linalg.cholesky(S)
        weights.append((np.linalg.inv(L).T, np.log(p)-np.log(np.diag(L)).sum()))
    return weights


def forward(panel, measure, model, prior):
    """No true test field or realized depth enters predictions."""
    rng = np.random.default_rng(20122603)
    act = model.actions
    H = model.H[act].reshape(-1,216)
    mu = model.mu[act].ravel()
    idx = bc.indices(act)
    C = bc.joint(model,model.K,.5)[np.ix_(idx,idx)]
    L = np.linalg.cholesky(block_diag(*model.R[act]))
    # Known alternative templates define the binary test, independent of actual test assignments.
    from .size_design import increments
    effect = np.stack([increments(k) for k in DEPTH]) @ H.T
    n = len(panel.fold)
    y = canonical(measure.Z,panel.slot_order).transpose(0,2,1,3).reshape(n,2,3,-1).transpose(0,2,1,3)
    eps = rng.standard_normal((n,2,2,128,len(mu)))@L.T
    signals = y[:,:2,:,None,:]+np.concatenate([eps,-eps],axis=3)
    pred = np.full((4,n,2,2,4,256), np.nan)
    for j,t in enumerate(STEPS):
        r = 16*t
        mix = nuisance(H[:r], C[:r,:r], prior)
        for k in np.unique(panel.fold):
            hold = panel.fold==k
            templates = forward_templates(y[~hold,:,:,:r],panel.depth[~hold],mu[:r],effect[:,:,:r])
            test = signals[hold,:,:,:,:r].reshape(-1,r)
            score = score_samples(test,templates,mix)
            pred[:,:,:,:,j,:][:,hold] = score.reshape(4,hold.sum(),2,2,256)
    assert np.isfinite(pred).all()
    return pred
