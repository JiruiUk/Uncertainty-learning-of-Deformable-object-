"""The resampling unit is a matched pair of objects."""
import numpy as np


def weights(n=512):
    draw=np.random.default_rng(13310111).integers(n,size=(10000,n))
    return np.stack([np.bincount(row,minlength=n) for row in draw]).astype(float)


def estimate(vals,include,W):
    assert len(include)==2*W.shape[1] and vals.shape==(int(include.sum()),)
    y=np.zeros(len(include))
    y[include]=vals
    denom=W@np.asarray(include,dtype=float).reshape(-1,2).sum(1)
    assert denom.min()>0
    z=(W@y.reshape(-1,2).sum(1))/denom
    return dict(mean=float(vals.mean()),ci95=np.percentile(z,[2.5,97.5]).tolist())


def individual_ap(t,prob):
    # Sum the precision at every positive's threshold, giving ties their joint precision.
    return np.array([np.mean([m[p>=v].mean() for v in p[m]]) for m,p in zip(t,prob)])


def holm(p):
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1.,np.maximum.accumulate((len(p)-np.arange(len(p)))*np.asarray(p)[order]))
    return adjusted
