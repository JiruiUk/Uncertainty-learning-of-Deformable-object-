"""Spatial spike-and-slab prior from the December 8 replay."""
import json
from types import SimpleNamespace
import numpy as np
import torch
from .actions import LOW, HIGH
from .scalar import material_priors
from .emulator import WEIGHTS, Forward, arrays, check_path, normalize, native_field

LOG_BASE = np.log(10000.)

BACKGROUND_DIM = 343
CELLS = 216

class VoxelSlab:
    """A continuous contrast and a thresholded latent field on fixed physical voxels."""

    def __init__(self, p, config, geometry):
        (centers, low, high) = geometry
        distance2 = np.square(centers[:, None] - centers).sum(-1)
        covariance = np.exp(-distance2 / (2 * config['correlation_m'] ** 2))
        self.root = p.to(np.linalg.cholesky(covariance))
        cell = ((p.rom.points.cpu().numpy() - low) / (high - low) * 6).astype(int).clip(0, 5)
        self.native_cell = torch.as_tensor(np.ravel_multi_index(cell.T, (6, 6, 6)), device='cpu')
        self.cutoff = config['cutoff']
        (self.lo, self.hi) = config['log_contrast_bounds']

    def increment(self, eps, present):
        latent = eps[:, BACKGROUND_DIM:-1] @ self.root.T
        contrast = self.lo + (self.hi - self.lo) * torch.special.ndtr(eps[:, -1])
        return ((latent > self.cutoff) & present[:, None].bool()) * contrast[:, None]


def slab(rom):
    """Use the fitted threshold and contrast range on the original physical cells."""
    centers = material_priors(LOW, HIGH)[0]
    p = SimpleNamespace(rom=rom, to=lambda x: torch.as_tensor(x, dtype=torch.float64))
    return VoxelSlab(p, json.loads((WEIGHTS / 'slab.json').read_text()), (centers, LOW, HIGH))

@torch.no_grad()
def encode_field(p, eps, j, h):
    z = p.z(eps[:, :BACKGROUND_DIM], j)
    (F, codes) = ([], [])
    indices = p.path_actions
    rom = p.rom
    for first in range(0, len(eps), 64):
        rows = slice(first, first + 64)
        if p.slab is None:
            loge = native_field(z[rows], p.H[h[rows]], rom.points, rom.W)
        else:
            loge = z[rows] @ rom.W.T + p.slab.increment(eps[rows], h[rows])[:, p.slab.native_cell]
        material = loge.exp() @ rom.P.T
        K = (material @ rom.Ke.reshape(len(rom.Ke), -1)).reshape(-1, rom.rank, rom.rank)
        L = torch.linalg.cholesky((K + K.transpose(1, 2)) / 2)
        U = torch.cholesky_solve(rom.force[:, indices][None].expand(len(loge), -1, -1), L)
        d = torch.einsum('aqr,bra->baq', rom.op[indices], U)
        compliance = d[:, :, 0]
        if not bool(torch.isfinite(d).all()) or bool((compliance <= 0).any()):
            raise ValueError('Invalid frozen ROM mechanics for prior draw')
        features = torch.cat(((rom.reference[indices][None] / compliance).log()[:, :, None], d[:, :, 1:] / compliance[:, :, None]), dim=2)
        full = torch.zeros((len(loge), 150, 9), device=loge.device, dtype=torch.float32)
        full[:, indices] = features.float()
        F.append(full)
        codes.append(p.model.material(loge.float()))
    return (torch.cat(F), torch.cat(codes))

def state_targets(p):
    z = p.z(p.eps[:, :BACKGROUND_DIM], p.j)
    shift = p.shift[p.h] if p.slab is None else p.slab.increment(p.eps, p.h)
    return z @ p.T.T + shift + LOG_BASE

def reset_slab(p, seed):
    p.rng = np.random.default_rng(seed)
    p.eps = p.to(p.rng.normal(size=(p.N, BACKGROUND_DIM + CELLS + 1)))
    p.j = torch.as_tensor(p.rng.choice(3, p.N, p=p.prior.jp), device='cpu')
    p.h = torch.as_tensor(p.rng.choice(2, p.N, p=p.prior.hp), device='cpu')
    p.w = p.to(np.full(p.N, 1 / p.N))
    (p.A, p.Y, p.diagnostics) = ([], [], [])
    p.ancestor = np.arange(p.N)
    (p.f, p.code) = p.encode(p.eps, p.j, p.h)

@torch.no_grad()
def update_slab(p, action, observation):
    """Use the production tempering and pCN moves on the augmented state."""
    p.A.append(int(action))
    p.Y.append(np.asarray(observation))
    joint = p.likelihood(p.f, p.code)
    old = joint[:, -2] if len(p.A) > 1 else joint.new_zeros(p.N)
    new = joint[:, -1]
    logw = p.w.log()
    (ess_values, acceptance) = ([], [])
    for beta in (0.25, 0.5, 0.75, 1.0):
        (p.w, ess) = normalize(logw + 0.25 * (new - old))
        ess_values.append(ess)
        if ess < p.N / 2:
            u = (p.rng.random() + np.arange(p.N)) / p.N
            indices = np.searchsorted(p.w.cpu().numpy().cumsum(), u).clip(max=p.N - 1)
            selected = torch.as_tensor(indices, device='cpu')
            (p.eps, p.j, p.h, p.f, p.code) = (x[selected] for x in (p.eps, p.j, p.h, p.f, p.code))
            (old, new) = (old[selected], new[selected])
            p.ancestor = p.ancestor[indices]
            p.w = p.to(np.full(p.N, 1 / p.N))
        for _ in range(2):
            eps = 0.95 * p.eps + np.sqrt(1 - 0.95 ** 2) * p.to(p.rng.normal(size=p.eps.shape))
            (j, h) = (p.j.clone(), p.h.clone())
            (change_j, change_h) = (p.rng.random(p.N) < 0.1, p.rng.random(p.N) < 0.2)
            j[torch.as_tensor(change_j, device='cpu')] = torch.as_tensor(p.rng.choice(3, change_j.sum(), p=p.prior.jp), device='cpu')
            h[torch.as_tensor(change_h, device='cpu')] = torch.as_tensor(p.rng.choice(2, change_h.sum(), p=p.prior.hp), device='cpu')
            (F, code) = p.encode(eps, j, h)
            trial = p.likelihood(F, code)
            prev = trial[:, -2] if len(p.A) > 1 else trial.new_zeros(p.N)
            curr = trial[:, -1]
            ratio = prev + beta * (curr - prev) - old - beta * (new - old)
            accepted = p.to(np.log(p.rng.random(p.N))) < ratio
            acceptance.append(float(accepted.double().mean()))
            for (target, proposal) in ((p.eps, eps), (p.j, j), (p.h, h), (p.f, F), (p.code, code), (old, prev), (new, curr)):
                target[accepted] = proposal[accepted]
        logw = p.w.log()
    p.diagnostics.append(dict(ESS_before_resampling_min=min(ess_values), ESS_final=float(1 / p.w.square().sum()), unique_ancestors=len(np.unique(p.ancestor)), move_acceptance=float(np.mean(acceptance))))

def quantile(values, weights, probabilities):
    order = torch.argsort(values, dim=0)
    ordered = torch.gather(values, 0, order)
    mass = torch.gather(weights[:, None].expand_as(values), 0, order).cumsum(0)
    return torch.stack([ordered[(mass >= q).long().argmax(0), torch.arange(values.shape[1], device=values.device)] for q in probabilities])


class Replay:
    """Sequential inference with the historical prior and frozen policy-matched head.

    A uses the 1,025-member geometry bank. B suppresses the inclusion. C uses
    the spatial slab. Provide observations in the order of the six selected actions.
    """

    def __init__(self, actions, arm='C', particles=2048, seed=1, forward=None):
        if arm not in ('A', 'B', 'C') or particles < 1:
            raise ValueError('Specify arm A, B or C and a positive number of particles')
        self.actions = check_path(actions)
        self.path_actions = sorted(set(self.actions.tolist()))
        self.N = particles
        model = forward if forward is not None else Forward()
        if model.label != '158':
            raise ValueError('Replay requires the frozen 158 encoder')
        self.model, self.rom = model.model, model.rom
        self.to = lambda x: torch.as_tensor(x, dtype=torch.float64)
        p = arrays('prior')
        hp = p['hp']
        if arm == 'B':
            hp = np.eye(1, len(hp))[0]
        elif arm == 'C':
            hp = np.array([hp[0], 1 - hp[0]])
        self.prior = SimpleNamespace(jp=p['jp'], hp=hp)
        self.H, self.T, self.shift = map(self.to, (p['H'], p['T'], p['shift']))
        self.chol = self.to(np.linalg.cholesky(p['covariance']))
        self.slab = slab(self.rom) if arm == 'C' else None
        self.R = self.to(arrays('sensor')['R'])
        for key, value in arrays('policy').items():
            setattr(self, key, self.to(value))
        self.cov_cache = {}
        if self.slab is None:
            self.reset(seed)
        else:
            reset_slab(self, seed)

    encode = encode_field

    def observe(self, observation):
        """Append one nine-channel observation and update the weighted particles."""
        y = np.asarray(observation, dtype=float)
        if y.shape != (9,) or not np.isfinite(y).all():
            raise ValueError('Expected nine finite observations')
        if len(self.A) >= 6:
            raise ValueError('A path contains six presses')
        action = self.actions[len(self.A)]
        if self.slab is None:
            self.update(action, y)
        else:
            update_slab(self, action, y)
        return self.diagnostics[-1]

    def estimate(self):
        """Return the mean and central 90 percent interval for each log modulus in Pa."""
        values = state_targets(self)
        return self.w @ values, quantile(values, self.w, (.05, .95))

    def terms(self, pred, code, A, steps):
        """Combine the depth-adjusted residual with the shared object effect."""
        L = torch.linalg.cholesky(self.R[A])
        mu = (pred[:, :, 32:] - self.center) / self.scale @ self.coeff + self.bias
        mu += (L @ self.offset[steps, :, None])[..., 0]
        key = tuple(A), tuple(steps)
        if key not in self.cov_cache:
            slots = (np.array(steps)[:, None] * 9 + np.arange(9)).ravel()
            sensor = torch.block_diag(*L)
            scaled = L * self.depth_scale[np.asarray(A) % 6 // 3, None, None]
            D = torch.block_diag(*scaled)
            design = scaled.reshape(-1, 9)
            V = D @ self.covariance[slots][:, slots] @ D.T + sensor @ sensor.T
            self.cov_cache[key] = V + design @ self.object_cov @ design.T
        return mu, self.cov_cache[key].expand(len(mu), -1, -1)

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        self.eps = self.to(self.rng.normal(size=(self.N, 343)))
        self.j = torch.as_tensor(self.rng.choice(3, self.N, p=self.prior.jp), device='cpu')
        self.h = torch.as_tensor(self.rng.choice(len(self.prior.hp), self.N, p=self.prior.hp), device='cpu')
        self.w = self.to(np.full(self.N, 1 / self.N))
        self.A = []
        self.Y = []
        self.ancestor = np.arange(self.N)
        self.diagnostics = []
        (self.f, self.code) = self.encode(self.eps, self.j, self.h)
        self.ll = self.to(np.zeros((self.N, 0)))

    def z(self, eps, j):
        return (self.chol[j] @ eps[:, :, None])[:, :, 0]

    @torch.no_grad()
    def update(self, a, y):
        self.A.append(int(a))
        self.Y.append(np.asarray(y))
        joint = self.likelihood(self.f, self.code)
        old = joint[:, -2] if len(self.A) > 1 else joint.new_zeros(self.N)
        new = joint[:, -1]
        logw = self.w.log()
        ess_values = []
        accepted = []
        for (beta0, beta) in zip([0.0, 0.25, 0.5, 0.75], [0.25, 0.5, 0.75, 1.0]):
            logw = logw + (beta - beta0) * (new - old)
            (self.w, ess) = normalize(logw)
            ess_values.append(ess)
            if ess < self.N * 0.5:
                u = (self.rng.random() + np.arange(self.N)) / self.N
                ids = np.searchsorted(np.cumsum(self.w.cpu().numpy()), u).clip(max=self.N - 1)
                ti = torch.as_tensor(ids, device='cpu')
                self.eps = self.eps[ti]
                self.j = self.j[ti]
                self.h = self.h[ti]
                self.f = self.f[ti]
                self.code = self.code[ti]
                old = old[ti]
                new = new[ti]
                self.ancestor = self.ancestor[ids]
                self.w = self.to(np.full(self.N, 1 / self.N))
            for sweep in range(2):
                e = 0.95 * self.eps + np.sqrt(1 - 0.95 ** 2) * self.to(self.rng.normal(size=(self.N, 343)))
                jj = self.j.clone()
                hh = self.h.clone()
                mj = self.rng.random(self.N) < 0.1
                mh = self.rng.random(self.N) < 0.2
                jj[torch.as_tensor(mj, device='cpu')] = torch.as_tensor(self.rng.choice(3, int(mj.sum()), p=self.prior.jp), device='cpu')
                hh[torch.as_tensor(mh, device='cpu')] = torch.as_tensor(self.rng.choice(len(self.prior.hp), int(mh.sum()), p=self.prior.hp), device='cpu')
                (F, code) = self.encode(e, jj, hh)
                ll = self.likelihood(F, code)
                pold = ll[:, -2] if len(self.A) > 1 else ll.new_zeros(self.N)
                pnew = ll[:, -1]
                ratio = pold + beta * (pnew - pold) - old - beta * (new - old)
                accept = self.to(np.log(self.rng.random(self.N))) < ratio
                accepted.append(float(accept.double().mean()))
                self.eps[accept] = e[accept]
                self.j[accept] = jj[accept]
                self.h[accept] = hh[accept]
                self.f[accept] = F[accept]
                self.code[accept] = code[accept]
                old[accept] = pold[accept]
                new[accept] = pnew[accept]
            logw = self.w.log()
        self.diagnostics.append(dict(step=len(self.A), ESS_before_resampling_min=min(ess_values), ESS_final=float(1 / self.w.square().sum()), unique_ancestors=int(len(np.unique(self.ancestor))), unique_structures=int(len(torch.unique(self.h))), move_acceptance=float(np.mean(accepted)), tempering=[0.25, 0.5, 0.75, 1.0]))

    def step_design(self, code, f, action, state, step):
        (raw, state) = self.model.step(code, f, action, state, step)
        action_vec = self.model.vectors[action].expand(len(code), -1)
        depth = action_vec[:, 9:10]
        local = (f.float() - self.model.fmean) / self.model.fstd
        X = torch.cat((state, local, action_vec, local * depth), dim=1)
        return (torch.cat((raw, X), dim=1), state)

    def rollout(self, F, code, A):
        state = code.new_zeros((len(code), self.model.cell.hidden_size))
        rows = []
        for (step, action) in enumerate(A):
            (row, state) = self.step_design(code, F[:, action], action, state, step)
            rows.append(row)
        width = self.model.cell.hidden_size + self.model.fmean.numel() * 2 + self.model.vectors.shape[1] + 32
        features = code.new_empty((len(code), 0, width)).double() if not rows else torch.stack(rows, 1).double()
        return (features, state)

    @torch.no_grad()
    def likelihood(self, F, code):
        k = len(self.A)
        ys = self.to(np.array(self.Y))
        values = []
        for first in range(0, len(F), 128):
            c = code[first:first + 128]
            (pred, _) = self.rollout(F[first:first + 128], c, self.A)
            (mu, V) = self.terms(pred, c, self.A, list(range(k)))
            L = torch.linalg.cholesky(V)
            r = (ys[None] - mu).reshape(len(pred), -1)
            white = torch.linalg.solve_triangular(L, r[:, :, None], upper=False)[:, :, 0]
            v = white.square() + 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)) + np.log(2 * np.pi)
            values.append(-0.5 * v.cumsum(1)[:, np.arange(k) * 9 + 8])
        return torch.cat(values)
