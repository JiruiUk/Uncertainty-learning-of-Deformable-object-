"""Scalar response model, Gaussian calibration and deployment prior."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from .actions import design_features, action_kernel, make_actions, lattice, interpolation, LOW, HIGH
from .posterior import Component, MaterialPosterior

def material_priors(low, high):
    """Continuous covariance mixture based on external geometry."""
    q = lattice((6, 6, 6))
    p = np.asarray(low) + (np.asarray(high) - low) * (q * 5 / 6 + 1 / 12)
    unit = (p - low) / (np.asarray(high) - low)
    grad = unit * 2 - 1
    distance = np.square(unit[:, None] - unit[None]).sum(-1)
    common = 0.4 ** 2 * np.ones((216, 216)) + 0.18 ** 2 * (grad @ grad.T)
    return (p, [common + amp ** 2 * np.exp(-distance / (2 * length ** 2)) + 0.035 ** 2 * np.eye(216) for (amp, length) in ((0.1, 0.3), (0.3, 0.3), (0.6, 0.18))], np.array([0.4, 0.4, 0.2]))

def region_quadrature(field):
    """Integrate the background field using public geometry."""
    (centers, _, w) = material_priors(field.low, field.high)
    offset = np.array(list(__import__('itertools').product((-0.25, 0.25), repeat=3)))
    points = (centers[:, None] + offset[None] * (field.high - field.low) / 6).reshape(-1, 3)
    W = interpolation(points, field.low, field.high, field.young_shape).reshape(216, 8, -1).mean(1)
    nodal_C = nodal_material_priors(field)
    return (centers, W, [W @ C @ W.T + np.eye(216) * 1e-10 for C in nodal_C], w)

def nodal_material_priors(field):
    unit = lattice(field.young_shape)
    gradient = unit * 2 - 1
    distance = np.square(unit[:, None] - unit[None]).sum(-1)
    common = 0.4 ** 2 * np.ones((len(unit), len(unit))) + 0.18 ** 2 * (gradient @ gradient.T)
    return [common + amp ** 2 * np.exp(-distance / (2 * length ** 2)) + 0.035 ** 2 * np.eye(len(unit)) for (amp, length) in ((0.1, 0.3), (0.3, 0.3), (0.6, 0.18))]

def design(H, Z, S, action, state, target):
    xe = H[action] @ target
    eta = state[-2] - np.log(15.0)
    rho = state[-1] - np.log(1050.0)
    return np.r_[Z[action], xe * S[action], eta * S[action], rho * S[action]]

def update_calibration(blocks, prior_mean, precision, prior_logdet):
    """Exact block-correlated Gaussian calibration including shared bias state."""
    dimension = len(prior_mean)
    G = precision.copy()
    h = np.zeros(dimension)
    rr = 0.0
    ld = 0.0
    count = 0
    for (D, y, V) in blocks:
        f = cho_factor(V, lower=True)
        residual = y - D @ prior_mean
        VD = cho_solve(f, D)
        Vr = cho_solve(f, residual)
        G += D.T @ VD
        h += D.T @ Vr
        rr += residual @ Vr
        ld += 2 * np.log(np.diag(f[0])).sum()
        count += len(y)
    g = cho_factor(G, lower=True)
    C = cho_solve(g, np.eye(dimension))
    mean = prior_mean + C @ h
    ll = -0.5 * (count * np.log(2 * np.pi) + ld + prior_logdet + 2 * np.log(np.diag(g[0])).sum() + rr - h @ C @ h)
    return (mean, C, float(ll))

def solver_residual_covariance(kernel, newton, mpm_sd, newton_sd, correlation):
    """The solver errors and their difference are correlated.

    In particular, an imprecise MPM model does not impose a variance floor on
    Newton observations. The discrepancy N-M has its derived cross-covariance.
    """
    n = np.asarray(newton)
    m = 1 - n
    return kernel * (mpm_sd ** 2 * m[:, None] * m[None] + newton_sd ** 2 * n[:, None] * n[None] + correlation * mpm_sd * newton_sd * (m[:, None] * n[None] + n[:, None] * m[None]))

def build(no_discrepancy=False):
    """Reconstruct the retained six-component December 5 prior on log(E / 10000 Pa)."""
    folder = Path(__file__).parent / 'weights'
    field = SimpleNamespace(low=LOW, high=HIGH, young_shape=(7, 7, 7))
    actions = make_actions(LOW, HIGH)
    (Z, S) = design_features(actions)
    info = json.loads((folder / 'scalar.json').read_text())
    with np.load(folder / 'scalar.npz', allow_pickle=False) as f:
        params = kernels = {k: f[k] for k in f.files}
    R = params['R']
    (centers, W, Cs, pws) = region_quadrature(field)
    components = []
    D0 = np.c_[Z, np.zeros((150, 18))]
    D0 = np.c_[D0, D0]
    Dg = np.c_[np.zeros((150, 10)), S, np.zeros((150, 12))]
    Dg = np.c_[Dg, Dg]
    De = np.c_[np.zeros((150, 16)), S, np.zeros((150, 6))]
    De = np.c_[De, De]
    Dr = np.c_[np.zeros((150, 22)), S]
    Dr = np.c_[Dr, Dr]
    D0 = np.c_[D0, np.eye(150), np.eye(150)]
    Dg = np.c_[Dg, np.zeros((150, 300))]
    De = np.c_[De, np.zeros((150, 300))]
    Dr = np.c_[Dr, np.zeros((150, 300))]
    for m in info['models']:
        beta = params[m['key'] + '_mean']
        Cb = params[m['key'] + '_cov']
        H0 = kernels[m['representation']]
        gain = Dg @ beta
        b = np.log(10000.0) + D0 @ beta
        H = gain[:, None] * H0
        eta = De @ beta
        rho = Dr @ beta
        kernel = action_kernel(actions, m['length'])
        base = m['newton_sd'] ** 2 * kernel + D0 @ Cb @ D0.T
        base += 0.25 ** 2 * (np.outer(eta, eta) + De @ Cb @ De.T) + 0.08 ** 2 * (np.outer(rho, rho) + Dr @ Cb @ Dr.T)
        gain_cov = Dg @ Cb @ Dg.T
        for (j, (C, pw)) in enumerate(zip(Cs, pws)):
            K = base + gain_cov * (H0 @ C @ H0.T)
            if no_discrepancy:
                K = np.zeros_like(K)
            history = info['history']
            components.append(Component(H, b, K, R, m['weight'] / info['retained_mass'] * pw, f"{m['key']}_prior{j}", C, history['variance'], history['phi'], history.get('mean', 0.0), history.get('mean_variance', 0.0)))
    return MaterialPosterior(np.zeros(216), Cs[0], components)
