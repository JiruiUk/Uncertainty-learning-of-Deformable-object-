"""Independent direct-solve audit of the 12-contact common-mask primary contrasts.

Call run(root, model) with hdepth_prepare.model() supplied by the caller.
Only signals.npz is consulted. No fit, search or archive writes occur here.
"""
import math
import numpy as np
from scipy.linalg import block_diag


def _ratio(num, den):
    if not math.isfinite(den) or den <= 1.e-12:
        raise ValueError('Degenerate registered ratio denominator')
    return num/den


def _loss(i, y, x, h, offset, c, B, pi, R, gram):
    # A6 vs B6, top depth 10 mm. Evaluate full-pixel truth on a single
    # observation, using the already camera-weighted Gram at each contact.
    a, b = 7, 9
    contrast = np.eye(17)[a] - np.eye(17)[b]
    sq = sum(contrast @ g @ contrast for g in gram)
    full = .5*math.erfc(-math.sqrt(sq/8.))
    delta = (x[[a,b]]-x[0]) @ h.T
    if np.array_equal(delta[0], delta[1]):
        return full-.5

    e = np.random.default_rng([14410102, i, 12]).standard_normal((192, 256))
    noise = np.linalg.cholesky(block_diag(*R)) @ np.column_stack((e, -e))
    # Each row below is one complete 192-dimensional observation. Direct
    # likelihood evaluation keeps the component-specific log determinant.
    observed = np.vstack([y[j]+noise.T for j in (a,b)]) - offset
    residual = np.stack([observed-prediction for prediction in delta])
    rhs = residual.reshape(-1, 192).T
    score = np.full(rhs.shape[1], -np.inf)
    for weight, cov in zip(pi, B):
        K = c + h @ cov @ h.T
        sign, logdet = np.linalg.slogdet(K)
        if sign <= 0:
            raise ValueError('Invalid background-marginalized covariance')
        dist2 = np.sum(rhs*np.linalg.solve(K, rhs), axis=0)
        score = np.logaddexp(score, math.log(weight)-.5*(logdet+dist2))
    scores_a, scores_b = score.reshape(2, 1024)
    margin = scores_a - scores_b
    margin[512:] *= -1
    acc = np.mean((margin > 0) + .5*(margin == 0))
    return full-acc


def _summary(v, draw, geometric):
    raw = np.array(v, dtype=float)
    if not np.isfinite(raw).all() or (geometric and np.any(raw <= 0)):
        raise ValueError('Undefined primary statistic')
    if geometric:
        mean = np.exp(np.mean(np.log(raw)))
        boot = np.exp(np.log(raw[draw]).mean(axis=1))
    else:
        mean = raw.mean()
        boot = raw[draw].mean(axis=1)
    return dict(values=raw.tolist(), mean=float(mean),
                ci=np.percentile(boot, [2.5,97.5]).tolist())


def run(root, model):
    mu, matrices, C, B, pi = model
    with np.load(root/'signals.npz', allow_pickle=False) as archive:
        actions = archive['actions']
        x, coeff, camera, gram = (np.asarray(archive[k], dtype=float)
                                  for k in ('x', 'coeff', 'R', 'gram'))
    if (actions.shape != (24, 12) or actions.dtype.kind not in 'iu'
            or np.any(actions < 0) or np.any(actions >= 150) or np.any(actions%6 < 3)
            or x.shape != (24,17,216) or coeff.shape != (24,12,17,16)
            or camera.shape != (24,12,16,16) or gram.shape != (24,12,17,17)):
        raise ValueError('Expected all 24 backgrounds, each with 12 deep actions')
    if not all(np.isfinite(t).all() for t in (x, coeff, camera, gram)):
        raise ValueError('Nonfinite common-mask inputs')

    values = dict(attenuation=[], depth=[], interaction=[], loss=[])
    deep = [a for a in range(150) if a%6 in (3,4,5)]
    for i, seq in enumerate(actions):
        index = [16*deep.index(a)+j for a in seq for j in range(16)]
        c = np.asarray(C[np.ix_(index, index)], dtype=float)
        h = np.asarray(matrices['N'][seq], dtype=float).reshape(192,216)
        y = coeff[i].swapaxes(0,1).reshape(17,192)
        d = y-y[0]
        q = (x[i]-x[i,0]) @ h.T

        def norm(u):
            return math.sqrt(u @ np.linalg.solve(c, u))

        def alpha(j):
            w = np.linalg.solve(c, q[j])
            return _ratio(w @ d[j], w @ q[j])

        values['attenuation'].append(_ratio(norm(d[8])/math.log(18), norm(d[6])/math.log(2)))
        values['depth'].append(alpha(7)-alpha(2))
        values['interaction'].append(_ratio(norm(d[10]-d[7]-d[9]),
                                            math.hypot(norm(d[7]), norm(d[9]))))
        values['loss'].append(_loss(i, y, x[i], h, mu[seq].ravel(), c, B, pi, camera[i], gram[i]))

    draw = np.random.default_rng(14410111).integers(24, size=(10000,24))
    return {name: _summary(v, draw, name=='attenuation') for name,v in values.items()}
