"""Direct Newton fits from the pilot, staged development and policy-matched models."""
import numpy as np
from scipy.linalg import block_diag

def fit_mean(X, Y):
    x = X.reshape(-1, X.shape[-1])
    y = Y.reshape(-1, Y.shape[-1])
    (center, scale) = (x.mean(axis=0), np.maximum(x.std(axis=0), 0.05))
    z = (x - center) / scale
    bias = y.mean(axis=0)
    ridge = 32.0
    coef = np.linalg.solve(z.T @ z + ridge * np.eye(z.shape[1]), z.T @ (y - bias))
    return (center, scale, coef, bias)

def predict_mean(head, X):
    (center, scale, coef, bias) = head
    return (X - center) / scale @ coef + bias

def predictive_terms(head, X, y, L):
    (center, scale, coeff, bias, cov, offset) = head
    m = (X - center) / scale @ coeff + bias + (L @ offset[:, :, None])[..., 0]
    records = []
    for k in range(len(m)):
        sensor = block_diag(*L[k])
        C = sensor @ (np.eye(54) + cov) @ sensor.T
        A = np.linalg.cholesky(C)
        e = y[k] - m[k]
        innovation = np.linalg.solve(A, e.ravel()).reshape(6, 9)
        hit = []
        width = []
        for i in range(6):
            j = i * 9
            link = np.linalg.solve(A[:j, :j], C[:j, j:j + 9]).T if j else np.empty((9, 0))
            err = e[i] - link @ innovation[:i].ravel()
            sd = np.sqrt(np.diag(C[j:j + 9, j:j + 9] - link @ link.T))
            w = 1.6448536269514722 * sd
            hit.append(np.abs(err) <= w)
            width.append(2 * w)
        q = np.square(innovation).sum(-1)
        q_raw = np.square(np.linalg.solve(L[k], e[..., None])[..., 0]).sum(-1)
        nll = 0.5 * (54 * np.log(2 * np.pi) + 2 * np.log(np.diag(A)).sum() + q.sum())
        records.append(dict(hit=np.asarray(hit).tolist(), width=np.asarray(width).tolist(), q=q.tolist(), sensor_q=q_raw.tolist(), nll=float(nll)))
    return records

def oas(x):
    (n, d) = x.shape
    S = x.T @ x / n
    mu = np.trace(S) / d
    alpha = np.mean(S ** 2)
    scale = (n + 1) * (alpha - mu ** 2 / d)
    shrink = np.clip((alpha + mu ** 2) / scale, 0, 1) if scale > 0 else 1.0
    return (1 - shrink) * S + shrink * mu * np.eye(d)

def covariance(first_four, X, clean, L):
    (center, scale, coeff, bias) = first_four
    e = np.linalg.solve(L, (clean - ((X - center) / scale @ coeff + bias))[..., None])[..., 0]
    offset = e.mean(0) * len(e) / (len(e) + 12)
    mat = oas((e - offset).reshape(-1, 54))
    return (mat, offset)

def cross_product(x):
    return (np.einsum('nki,nkj->ij', x.sum(1, keepdims=True), x.sum(1, keepdims=True)) - np.einsum('nki,nkj->ij', x, x)) / (len(x) * 6 * 5)

def ridge(X, y, weight):
    x = X.reshape(-1, X.shape[-1])
    obs = y.reshape(-1, 9)
    w = np.repeat(weight, 6)
    center = np.average(x, axis=0, weights=w)
    scale = np.maximum(np.sqrt(np.average((x - center) ** 2, axis=0, weights=w)), 0.05)
    standardized = (x - center) / scale
    bias = np.average(obs, axis=0, weights=w)
    coefficients = np.linalg.solve(standardized.T @ (w[:, None] * standardized) + 32 * np.eye(len(center)), standardized.T @ (w[:, None] * (obs - bias)))
    return dict(center=center, scale=scale, coeff=coefficients, bias=bias)

def mean(par, X):
    return (X - par['center']) / par['scale'] @ par['coeff'] + par['bias']

def calibration(d, par):
    mark = d['cal']
    w = d['weights'][mark]
    X = d['X']
    y = d['y']
    predictions = mean(par, X[mark])
    for (j, i) in enumerate(np.flatnonzero(mark)):
        if d['fit'][i]:
            keep = d['fit'] & (d['name'] != d['name'][i])
            predictions[j] = mean(ridge(X[keep], y[keep], d['weights'][keep]), X[i])
    e = y[mark] - predictions
    e = np.linalg.solve(d['L'][mark], e[..., None])[..., 0]
    offset = np.average(e, axis=0, weights=w) * w.sum() / (w.sum() + 12)
    residual = e - offset
    depth = d['actions'][mark] % 6 // 3
    energy = (residual ** 2).mean(2)
    sample_w = np.repeat(w, 6).reshape(-1, 6)
    overall_energy = np.average(energy, weights=sample_w)
    scale = []
    for i in (0, 1):
        yes = depth == i
        tw = sample_w[yes]
        scale.append(np.sqrt((tw @ energy[yes] + 12 * overall_energy) / (tw.sum() + 12) / overall_energy))
    scales = np.array(scale)
    x = residual / scales[depth][..., None]
    v = x.reshape(len(x), 54)
    S = v.T @ (w[:, None] * v) / w.sum()
    trace = np.trace(S) / 54
    alpha = np.mean(S ** 2)
    denom = (w.sum() + 1) * (alpha - trace ** 2 / 54)
    shrink = np.clip((alpha + trace ** 2) / denom, 0, 1) if denom > 0 else 1.0
    covariance = (1 - shrink) * S + shrink * trace * np.eye(54)
    empirical = sum((s * cross_product(row[None]) for (row, s) in zip(x, w))) / w.sum()
    blocks = covariance.reshape(6, 9, 6, 9).transpose(0, 2, 1, 3)
    difference = empirical - blocks[~np.eye(6, dtype=bool)].mean(0)
    (values, vectors) = np.linalg.eigh((difference + difference.T) / 2)
    shared = vectors * np.maximum(values, 0) @ vectors.T
    return dict(covariance=covariance, offset=offset, depth_scale=scales, object_cov=shared)
