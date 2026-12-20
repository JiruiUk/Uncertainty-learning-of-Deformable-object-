"""Opt-in spatial-response study. No policy, simulator or truth inputs.

The archived sampler evolves the same latent sparse increments. Integrating
the smooth Gaussian background leaves an exact three-component likelihood
for any deterministic g(s) in y = mu + H b + g(s) + e. A zero increment must
map to zero. All arms use the same correlated observation covariance.
"""
import hashlib
from types import SimpleNamespace
import numpy as np
from scipy.linalg import cholesky, solve_triangular
import torch

from .. import blind_contact as bc


SCHEDULE = (135, 47, 22, 10, 117, 16, 89, 111, 59, 137, 28, 81)
TARGETS = (0, 1, 3, 6, 12)
_CACHE = None


def _runtime(device):
    """Use the released copy of the same sparse sampler, including its RNG policy."""
    from .. import smc
    if device != smc.DEVICE or smc.N != 2048:
        raise ValueError("Set PALPATION_DEVICE before importing research.smc.")
    return smc


def _prefix(H, C, covariances, jp, device):
    """Precompute the marginal whitener and b | y,s,j Gaussian for one prefix."""
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float64, device=device)

    m = H.shape[0]
    W, log_weights, gains, roots = [], [], [], []
    for B, p in zip(covariances, jp):
        HB = H @ B
        if m:
            L = cholesky(C + HB @ H.T, lower=True)
            U = solve_triangular(L, np.eye(m), lower=True).T
            gain_t = U @ (U.T @ HB)
            P = B - HB.T @ gain_t
            log_weights.append(np.log(p)-np.log(np.diag(L)).sum())
        else:
            U, gain_t, P = np.empty((0, 0)), HB, B
            log_weights.append(np.log(p))
        W.append(U)
        gains.append(tensor(gain_t))
        roots.append(tensor(cholesky((P + P.T)*.5, lower=False)))
    return SimpleNamespace(m=m, W=tensor(np.hstack(W)), logw=tensor(log_weights),
                           gains=gains, roots=roots)


def _prepare(model, prior, device):
    """Single-entry cache of design constants, independent of y, s and g."""
    global _CACHE
    a = np.asarray(model.actions)
    if a.dtype.kind not in 'iu' or a.shape != (12,) or tuple(a) != SCHEDULE:
        raise ValueError('Expected the archived common S schedule')
    if (prior.precision.shape != (3,216,216) or prior.root.shape != (216,216)
            or prior.jp.shape != (3,) or not np.isclose(prior.jp.sum(), 1.)
            or min(prior.jp) <= 0 or not 0 < prior.hp[0] < 1):
        raise ValueError('Unexpected prior')
    H = model.H[a].reshape(192,216)
    idx = bc.indices(a)
    digest = hashlib.sha256()
    for v in (H, model.K[np.ix_(idx,idx)], model.D, model.R[a], model.F[a],
              prior.precision, prior.jp):
        digest.update(np.ascontiguousarray(v, dtype=np.float64))
    key = device, digest.digest()
    if _CACHE is None or key != _CACHE[0]:
        C = bc.joint(model, model.K, .5)[np.ix_(idx,idx)]
        B = np.linalg.inv(np.asarray(prior.precision, dtype=np.float64))
        B = (B+B.transpose(0,2,1))*.5
        params = tuple(_prefix(H[:m], C[:m,:m], B, prior.jp, device)
                       for m in range(0,193,16))
        _CACHE = key, params
    return _CACHE[1]


class _Law:
    """Prefix log likelihoods are normalized by the analytic null density.

    This constant cancels from every temperature and pCN ratio. The archived
    update's cumulative evidence now directly estimates the slab log Bayes
    factor relative to the null at each prefix.
    """
    def __init__(self, params, y, feature, t):
        self.p = params
        self.y = y[:params.m]
        self.feature, self.t = feature, t
        self.white = (self.y @ params.W).reshape(3,params.m)
        self.logw = torch.log_softmax(params.logw - .5*self.white.square().sum(-1), dim=-1)

    def response(self, s):
        if self.t == 0:
            return s[..., :0].double()
        g = self.feature(s, self.t)
        if g.shape != (*s.shape[:-1],self.p.m) or g.device != s.device:
            raise ValueError('Expected one 16D response per prefix action and particle')
        return g.double()

    def logits(self, g):
        q = (g @ self.p.W).reshape(*g.shape[:-1],3,self.p.m)
        return self.logw + (q * (self.white - .5*q)).sum(-1)

    def likelihood(self, s):
        if self.t == 0:
            return torch.zeros(s.shape[:-1], device=s.device, dtype=torch.float64)
        return torch.logsumexp(self.logits(self.response(s)), dim=-1)

    def sample(self, runtime, slab, activation, generator):
        active = runtime.uniform((*slab.shape[:2],1),generator) < activation
        s = slab * active
        g = self.response(s)
        weights = torch.softmax(self.logits(g),dim=-1).cumsum(-1)
        pick = runtime.uniform((*slab.shape[:2],1),generator)
        j = (pick > weights).sum(-1).clamp_max(2)
        noise = runtime.randn(s.shape,generator).double()
        out = s.double()
        residual = self.y - g
        for k, (gain, root) in enumerate(zip(self.p.gains,self.p.roots)):
            out += ((residual @ gain) + noise @ root) * (j == k)[...,None]
        return out[0]


def _record(t, unit, runtime, z, law, evidence, root, config, log_odds, generator):
    draws, increment, probability = [], [], []
    for chain, logbf in zip(z, evidence):
        slab = runtime.shift(chain, root, config)
        activation = torch.sigmoid(logbf+log_odds)
        draws.append(law.sample(runtime,slab,activation,generator))
        increment.append(activation*slab.double().mean((0,1)))
        probability.append(activation*(slab>0).double().mean((0,1)))
    samples = torch.stack(draws)
    x = samples.flatten(0,1)
    scale = x.mean(-1)
    tails = [int(q*len(x)) for q in (.05,.25,.75,.95)]
    return dict(mean=x.mean(0), var=x.var(0,unbiased=False),
                prob=torch.stack(probability).mean(0),
                mean_increment=torch.stack(increment).mean(0),
                bounds=x.sort(dim=0).values[tails],
                p_bounds=(x-scale[:,None]).sort(dim=0).values[tails],
                fixed=x[:,unit], scale=scale, chain_mean=samples.mean(1))


@torch.no_grad()
def run(model, prior, config, obs, seed, feature, unit, device='cpu'):
    """Invert one noisy, uncentered (12,16) path. Feature takes (s,t).

    Inputs and outputs of feature preserve the leading batch and particle
    dimensions. It returns g(s) for the first t commands, excluding mu.
    Prefix summaries pool 4096 samples. Ancestors refer to a single contact.
    """
    device = str(device)
    runtime = _runtime(device)
    if (config['samples'] != runtime.N or np.shape(obs)!=(12,16)
            or not np.isfinite(obs).all() or not 0 <= unit < 216):
        raise ValueError('Unexpected SMC settings or observation')
    params = _prepare(model, prior, device)
    y = torch.as_tensor((obs-model.mu[model.actions]).ravel(),dtype=torch.float64,device=device)
    root = torch.as_tensor(prior.root, dtype=torch.float32,device=device)
    seed = int(seed)
    gen = [torch.Generator(device=device).manual_seed(seed+i) for i in range(2)]
    recorder = torch.Generator(device=device).manual_seed(seed+4)
    z = [runtime.randn((1,runtime.N,217),g) for g in gen]
    evidence = [torch.zeros(1,device=device,dtype=torch.float64) for _ in gen]
    log_odds = float(np.log((1-prior.hp[0])/prior.hp[0]))
    rows, ancestors, acceptance = [], [], []
    for t in range(13):
        law = _Law(params[t],y,feature,t)
        if t:
            counts, rate = [], []
            for k, g in enumerate(gen):
                z[k], extra, n, a = runtime.update(z[k],root,config,previous,law,g,t==1)
                evidence[k] += extra
                counts.append(n[0])
                rate.append(a[0])
            ancestors.append(counts)
            acceptance.append(rate)
        if t in TARGETS:
            outgen = recorder if t in (6,12) else (
                torch.Generator(device=device).manual_seed(seed+500000+t))
            rows.append(_record(t,unit,runtime,z,law,evidence,root,config,log_odds,outgen))
        previous = law
    result = {key:torch.stack([row[key] for row in rows]).cpu().numpy() for key in rows[0]}
    result.update(ancestors=np.asarray(ancestors,np.int32), acceptance=np.asarray(acceptance))
    if (not all(np.isfinite(v).all() for v in result.values())
            or result['ancestors'].min()<1 or result['ancestors'].max()>runtime.N):
        raise FloatingPointError('Invalid posterior summary')
    return result
