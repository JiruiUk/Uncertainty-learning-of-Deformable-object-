import numpy as np
from scipy.linalg import solve, solve_triangular

from .. import blind_contact as bc

SEED = 20122612
GRID = (.001,.01,.1,1.,10.,100.)
S = (135,47,22,10,117,16,89,111,59,137,28,81)
DENOM = 5.*np.log(4.)**2
ARMS = ('linear','nonlinear')


def metric():
    """The center-to-center length scale is one 10 mm cell."""
    p = np.indices((6,6,6),dtype=float).reshape(3,216).T
    d2 = np.square(p[:,None]-p[None,:]).sum(-1)
    return .5*(np.eye(216)+np.exp(-.5*d2))


def kernel(s, centers, G, arm):
    """Unnormalized kernel evaluated at one or many raw log increments."""
    def L(x,y):
        return np.asarray(x,dtype=float) @ (G @ np.asarray(y,dtype=float).T) / DENOM

    def u(x):
        return (-np.log(4.)/.75)*np.expm1(-np.asarray(x,dtype=float))

    if arm == 'linear':
        return L(s,centers)
    if arm == 'nonlinear':
        t = L(u(s),u(centers))
        return L(s,centers)+t+t*t
    raise ValueError(f'Unknown arm {arm}')


def partition(s,factors):
    """Freeze folds on lexicographically sorted tuples before assigning rows."""
    if s.shape!=(288,216) or factors.shape!=(288,4) or factors.dtype.kind not in 'iu':
        raise ValueError('Expected training factors and increments only')
    tuples,first,group,counts = np.unique(
        factors,axis=0,return_index=True,return_inverse=True,return_counts=True)
    group = group.reshape(-1)
    expected = np.indices((3,4,3,4)).reshape(4,-1).T
    if (not np.array_equal(tuples,expected[expected.sum(1)%3!=0]) or not np.all(counts==3)):
        raise ValueError('Tuple set or counts differ from the training design')
    centers = s[first]
    if not np.array_equal(centers[group],s) or len(np.unique(centers,axis=0))!=len(tuples):
        raise ValueError('Training centers must be distinct and constant within tuple')
    order = np.random.default_rng(SEED).permutation(len(tuples))
    fold = np.empty(len(tuples),dtype=int)
    fold[order] = np.repeat(np.arange(6),16)
    return centers,group,fold[group]


def validate(x,s,factors,clean,ids,actions,schedule):
    if (x.shape!=(288,216) or s.shape!=x.shape or factors.shape!=(288,4)
            or clean.shape!=(288,12,16) or not np.array_equal(ids,np.arange(288))
            or actions.shape!=(288,12) or not np.all(actions==schedule)
            or any(not np.isfinite(a).all() for a in (x,s,clean)) or np.any(s<0)):
        raise ValueError('Training fields, identities or paths inconsistent')


def grouped_fit(gram,target,group,fold,C):
    """Use fold-local mean diagonal scaling. Collapse duplicates only after refitting."""
    K = gram[np.ix_(group,group)]
    L = np.linalg.cholesky(C)

    def ridge_solve(k,y,scale):
        ridge = float(scale*k.diagonal().mean())
        if not ridge>0:
            raise ValueError('No positive kernel scale')
        coef = solve(k+ridge*np.eye(len(k)),y,assume_a='pos')
        return coef,ridge

    def norm2(error):
        return np.square(solve_triangular(L,error.T,lower=True)).sum(0)

    pred = np.full((len(GRID),*target.shape),np.nan)
    scores = np.empty((6,len(GRID)))
    for j in range(6):
        va = fold==j
        if not va.any() or np.any(np.isin(group[va],group[~va])):
            raise ValueError('Invalid tuple fold')
        train = K[np.ix_(~va,~va)]
        test = K[np.ix_(va,~va)]
        for k,scale in enumerate(GRID):
            dual,_ = ridge_solve(train,target[~va],scale)
            pred[k,va] = test @ dual
            scores[j,k] = norm2(target[va]-pred[k,va]).mean()
    if not np.isfinite(pred).all() or not np.isfinite(scores).all():
        raise ValueError('Invalid out-of-fold predictions')
    cv = scores.mean(0)
    best = int(cv.argmin())
    error = target-pred[best]
    by_object = norm2(error)
    np.testing.assert_allclose(by_object.mean(),cv[best],rtol=1e-10)
    # No held-out tuples enter this full-training refit.
    dual,ridge = ridge_solve(K,target,GRID[best])
    coef = np.zeros((len(gram),target.shape[1]))
    np.add.at(coef,group,dual)
    compressed = gram[group] @ coef
    np.testing.assert_allclose(compressed,K@dual,rtol=1e-9,atol=1e-8)
    report = dict(grid=list(GRID),cv_norm2=cv.tolist(),fold_norm2=scores.tolist(),
                  selected=GRID[best],ridge=ridge,mean_diagonal=float(K.diagonal().mean()),
                  oof_chi2_per_dimension=float(by_object.mean()/target.shape[1]),
                  oof_rmse=float(np.sqrt(np.mean(error**2))),
                  train_chi2_per_dimension=float(norm2(target-compressed).mean()/target.shape[1]))
    return coef,report



def refit(model, directory):
    """Select and fit both response corrections using only 288 training objects."""
    with np.load(directory/'train_fields.npz',allow_pickle=False) as f:
        x,s,factors=f['x'],f['s'],f['factors']
    with np.load(directory/'train_signals.npz',allow_pickle=False) as f:
        clean,ids,paths=f['clean'],f['object_id'],f['actions']
    if not np.array_equal(model.actions,S):
        raise ValueError('Frozen S actions required')
    validate(x,s,factors,clean,ids,paths,model.actions)
    centers,group,fold = partition(s,factors)
    a = model.actions
    H = model.H[a].reshape(192,216)
    target = (clean-model.mu[a]).reshape(len(s),192)-x@H.T
    idx = bc.indices(a)
    C = bc.joint(model,model.K,.5)[np.ix_(idx,idx)]
    G = metric()
    params = dict(G=G,centers=centers)
    baseline = solve_triangular(np.linalg.cholesky(C),target.T,lower=True)
    record = dict(seed=SEED,fold_by_id=fold.tolist(),tuple_by_id=group.tolist(),
                  objects=len(x),tuples=len(centers),actions=a.tolist(),
                  baseline_chi2_per_dimension=float(np.mean(baseline**2)),
                  baseline_rmse=float(np.sqrt(np.mean(target**2))),arms={})
    zero = np.zeros((1,216))
    for arm in ARMS:
        K = kernel(centers,centers,G,arm)
        coef,info = grouped_fit(K,target,group,fold,C)
        g0 = zero@H.T+kernel(zero,centers,G,arm)@coef
        if not np.all(g0==0) or not np.isfinite(coef).all():
            raise ValueError(f'Null response or coefficient failure for {arm}')
        info['g0_max'] = float(np.max(np.abs(g0)))
        record['arms'][arm] = info
        params[arm+'_coef'] = coef
    return params,record
