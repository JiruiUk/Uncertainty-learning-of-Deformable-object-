"""Supplementary sparse-increment inversion under hidden or known background.

Use only the continuous shape-free prior. The hidden branch follows the
archived spatial sampler exactly. The known branch removes H b from the
observation and conditions on b without drawing any background components.
No label, depth, volume or possible increment templates enter either branch.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
import torch

from .. import blind_contact as bc
from . import sampler as smc


TARGETS = (1, 3, 6, 12)


def _condition(model, obs, background, device):
    """Return the oracle-centered data and right whitener for all prefixes."""
    a = np.asarray(model.actions)
    b = np.asarray(background, dtype=np.float64)
    if a.dtype.kind not in 'iu' or a.shape != (12,) or tuple(a) != smc.SCHEDULE:
        raise ValueError('Expected the archived common S schedule')
    if b.shape != (216,) or not np.isfinite(b).all():
        raise ValueError('Expected a finite background field of shape (216,)')
    y = (obs-model.mu[a]).ravel() - model.H[a].reshape(192, 216) @ b
    idx = bc.indices(a)
    C = bc.joint(model, model.K, .5, sensor=True)[np.ix_(idx, idx)]
    # For a leading block of a lower triangular matrix, inversion commutes
    # with prefix extraction. Thus one joint Cholesky works at every step.
    L = cholesky(C, lower=True)
    W = solve_triangular(L, np.eye(len(L)), lower=True).T
    return (torch.as_tensor(y, dtype=torch.float64, device=device),
            torch.as_tensor(W, dtype=torch.float64, device=device))


class _Known:
    """One Gaussian log likelihood ratio against the null, with b given."""
    def __init__(self, y, W, feature, t):
        self.t, self.feature = t, feature
        self.m = 16*t
        self.W = W[:self.m, :self.m]
        self.white = y[:self.m] @ self.W

    def likelihood(self, s):
        if self.t == 0:
            return torch.zeros(s.shape[:-1], device=s.device, dtype=torch.float64)
        g = self.feature(s, self.t)
        if g.shape != (*s.shape[:-1], self.m) or g.device != s.device:
            raise ValueError('Expected one 16D response per prefix action and particle')
        q = g.double() @ self.W
        return (q * (self.white - .5*q)).sum(-1)


def _moments(runtime, z, root, config, evidence, log_odds):
    # Average over the binary null analytically, retaining empty slabs.
    # Their maximum, occupied volume and contribution to active mass are zero.
    probs, increments, strengths, masses = [], [], [], []
    for chain, logbf in zip(z, evidence):
        s = runtime.shift(chain, root, config)
        activation = torch.sigmoid(logbf + log_odds)
        peak = s.amax(dim=-1)
        probs.append(activation*(s > 0).double().mean((0, 1)))
        increments.append(activation*s.double().mean((0, 1)))
        strengths.append(activation*peak.double().mean())
        masses.append(activation*(peak > 0).double().mean())
    p = torch.stack(probs)
    # Each voxel has side 10 mm and volume 1 cm^3.
    volume = p.sum(-1)
    strength = torch.cat(strengths)
    return dict(prob=p.mean(0), mean_increment=torch.stack(increments).mean(0),
                volume=volume.mean(), strength=strength.mean(), mass=torch.cat(masses).mean(),
                chain_volume=volume, chain_strength=strength)


@torch.no_grad()
def run(model, prior, config, obs, seed, feature, background=None, device='cpu'):
    """Invert one uncentered noisy path with two archived SMC chains.

    Feature is a response.Response for the full S schedule. Use a
    fixed log-background field (216,) only for the known-background oracle.
    Moments at 1, 3, 6 and 12 contacts include the point mass at zero.
    Ancestor counts and acceptance rates are per contact and chain.
    """
    device = str(device)
    runtime = smc._runtime(device)
    if (config['samples'] != runtime.N or np.shape(obs) != (12, 16)
            or not np.isfinite(obs).all() or not 0 < prior.hp[0] < 1):
        raise ValueError('Unexpected SMC settings or observation')
    if background is None:
        params = smc._prepare(model, prior, device)
        y = torch.as_tensor((obs-model.mu[model.actions]).ravel(),
                            dtype=torch.float64, device=device)

        def law(t):
            return smc._Law(params[t], y, feature, t)
    else:
        y, W = _condition(model, obs, background, device)

        def law(t):
            return _Known(y, W, feature, t)

    root = torch.as_tensor(prior.root, dtype=torch.float32, device=device)
    gen = [torch.Generator(device=device).manual_seed(int(seed)+i) for i in range(2)]
    z = [runtime.randn((1, runtime.N, 217), g) for g in gen]
    evidence = [torch.zeros(1, device=device, dtype=torch.float64) for _ in gen]
    log_odds = float(np.log((1-prior.hp[0])/prior.hp[0]))
    rows = []
    ancestors = np.empty((12, 2), dtype=np.int32)
    acceptance = np.empty((12, 2), dtype=np.float32)
    previous = law(0)
    for t in range(1, 13):
        current = law(t)
        for k, g in enumerate(gen):
            z[k], extra, n, a = runtime.update(z[k], root, config, previous, current, g, t == 1)
            evidence[k] += extra
            ancestors[t-1, k], acceptance[t-1, k] = n[0], a[0]
        if t in TARGETS:
            rows.append(_moments(runtime, z, root, config, evidence, log_odds))
        previous = current
    result = {k: torch.stack([row[k] for row in rows]).cpu().numpy() for k in rows[0]}
    result.update(ancestors=ancestors, acceptance=acceptance)
    if (not all(np.isfinite(v).all() for v in result.values())
            or ancestors.min() < 1 or ancestors.max() > runtime.N
            or acceptance.min() < 0 or acceptance.max() > 1):
        raise FloatingPointError('Invalid posterior summary')
    return result
