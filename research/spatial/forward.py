"""Diagnostics with the true fields supplied only at evaluation."""
import numpy as np
from scipy.linalg import solve_triangular
from . import fit, score as sc


def forward(x,s,model,params):
    """Known x and s remove background uncertainty. The corrections act on s only."""
    a = model.actions
    base = x@model.H[a].reshape(192,216).T+model.mu[a].ravel()
    result = {'H':base}
    for arm in fit.ARMS:
        K = fit.kernel(s,params['centers'],params['G'],arm)
        result[arm] = base+K@params[arm+'_coef']
    return result


def errors(clean,Z,mean,C):
    """Top-left Cholesky blocks give the exact joint covariance of each prefix."""
    z = solve_triangular(np.linalg.cholesky(C),(Z-mean).T,lower=True).T
    m = np.asarray(sc.STEPS[1:])*16

    def mse(v):
        return np.cumsum(v*v,axis=1)[:,m-1]/m

    return dict(clean_rmse=np.sqrt(mse(clean-mean)),noisy_chi2_per_dimension=mse(z))


def tables(values,f,draws=sc.REPS):
    """Use the inverse scorer's ordered cohorts and the identical bootstrap stream."""
    rng = np.random.default_rng(sc.SEED)
    summary,paired = [],[]
    for cohort,ids in sc.cohorts(f):
        W = sc.resample(f[ids],rng,draws)
        base = dict(cohort=cohort,n_objects=len(ids),n_units=len(ids) if cohort=='null' else len(ids)//2)
        for k,t in enumerate(sc.STEPS[1:]):
            head = dict(**base,presses=t)
            estimates = {}
            for arm in sc.ARMS:
                rows = {name:data[ids,k] for name,data in values[arm].items()}
                estimates[arm] = sc.aggregate(rows,W,np.ones(len(ids)))
                summary.extend(sc.intervals(dict(**head,arm=arm),estimates[arm]))
            for a,b in sc.COMPARISONS:
                deltas = {name:v-estimates[b][name] for name,v in estimates[a].items()}
                paired.extend(sc.intervals(dict(**head,arm=a,reference=b),deltas))
    return summary,paired
