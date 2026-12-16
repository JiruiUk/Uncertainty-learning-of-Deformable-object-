"""Material-group calibrated mean and correlated 54-dimensional error law."""
import numpy as np
import torch
from scipy.optimize import minimize

def action_weights(points, actions):
    p = np.asarray(points)
    out = []
    for a in actions:
        q = p - np.asarray(a['pose']['point'])
        n = np.asarray(a['pose']['normal'])
        depth = -(q @ n)
        perp = q + depth[:, None] * n
        w = np.exp(-np.square(perp).sum(1) / (2 * 0.012 ** 2) - np.maximum(depth, 0) / 0.03)
        out.append(w / w.sum())
    return np.asarray(out)

@torch.no_grad()
def field_features(logfield, weights):
    """Same total native field => identical correction, including aliases."""
    bulk = logfield.mean(1)
    m = logfield.max(1).values
    e = torch.exp(4 * (logfield - m[:, None]))
    g = (m + torch.log(e.mean(1)) / 4 - bulk).clamp_min(0) / np.log(20)
    local = (m[:, None] + torch.log(e @ weights.T) / 4 - bulk[:, None]).clamp_min(0) / np.log(20)
    return torch.cat((bulk[:, None], g[:, None], local), 1)

def raw_features(pack, actions):
    ids = torch.as_tensor(actions, device=pack.device, dtype=torch.long)
    local = pack[:, 2 + ids]
    b = pack[:, 0, None].expand_as(local)
    g = pack[:, 1, None].expand_as(local)
    return torch.stack((b, g, local, g * local), -1)

def design_np(features, actions, steps, mean, std):
    f = (features - mean) / std
    step = np.eye(6)[steps]
    face = np.eye(5)[np.asarray(actions) // 30][:, 1:]
    return (np.concatenate((np.broadcast_to(step, (len(f), len(steps), 6)), np.broadcast_to(face, (len(f), len(steps), 4)), f), -1), f)

def shrink_corr(S, n):
    S = (S + S.T) / 2
    s = np.sqrt(np.maximum(np.diag(S), 1e-12))
    R = S / np.outer(s, s)
    p = len(R)
    tr = np.trace(R)
    tr2 = np.square(R).sum()
    den = (n + 1 - 2 / p) * (tr2 - tr * tr / p)
    a = min(1.0, max(0.0, ((1 - 2 / p) * tr2 + tr * tr) / den)) if den > 0 else 1.0
    R = (1 - a) * R + a * np.eye(p)
    R = (R + R.T) / 2
    R += np.eye(p) * 1e-09
    d = np.sqrt(np.diag(R))
    return (R / np.outer(d, d), a)

def fit_error(residual, features, actions, groups, sensor):
    """Fit calibration residuals for eight iterations with fixed settings."""
    (n, k, d) = residual.shape
    assert (k, d) == (6, 9)
    unique = sorted(set(groups))
    w = np.array([1 / groups.count(g) for g in groups])
    neff = w.sum()
    raw = features
    fm = np.average(raw.reshape(n * 6, 4), axis=0, weights=np.repeat(w, 6))
    fs = np.maximum(np.sqrt(np.average((raw - fm).reshape(n * 6, 4) ** 2, axis=0, weights=np.repeat(w, 6))), 0.05)
    H = []
    F = (raw - fm) / fs
    for i in range(n):
        H.append(np.c_[np.eye(6), np.eye(5)[actions[i] // 30][:, 1:], F[i]])
    H = np.asarray(H)
    p = H.shape[-1]
    X = np.array([np.kron(h, np.eye(9)) for h in H])
    r = (residual / sensor).reshape(n, 54)
    beta = np.zeros(p * 9)
    Q = np.eye(p * 9) * 25.0
    cell = np.ones((6, 9))
    G = np.eye(6)
    C = np.eye(9)
    amp = np.zeros(4)
    history = []
    for iteration in range(8):
        D = np.exp(np.tanh(F) @ amp)[:, :, None] * cell[None]
        K0 = np.kron(G, C)
        inv0 = np.linalg.inv(K0)
        S = K0[None] * D.reshape(n, 54, 1) * D.reshape(n, 1, 54)
        Sinv = inv0[None] / D.reshape(n, 54, 1) / D.reshape(n, 1, 54)
        precision = np.eye(p * 9) / 25.0
        rhs = np.zeros(p * 9)
        for i in range(n):
            precision += w[i] * X[i].T @ Sinv[i] @ X[i]
            rhs += w[i] * X[i].T @ Sinv[i] @ r[i]
        Q = np.linalg.inv(precision)
        beta = Q @ rhs
        E = (r - np.einsum('nij,j->ni', X, beta)).reshape(n, 6, 9)
        ampD = np.exp(np.tanh(F) @ amp)
        df = max(neff - p / 6, 1.0)
        cell = np.sqrt(np.maximum(np.einsum('n,nkc->kc', w, (E / ampD[:, :, None]) ** 2) / df, 1e-10))
        U = E / (cell[None] * ampD[:, :, None])
        for _ in range(3):
            Ci = np.linalg.inv(C)
            Gi = np.linalg.inv(G)
            cs = np.einsum('n,nki,kl,nlj->ij', w, U, Gi, U) / (6 * neff)
            (C, ac) = shrink_corr(cs, 6 * neff - p)
            gs = np.einsum('n,nki,ij,nlj->kl', w, U, Ci, U) / (9 * neff)
            (G, ag) = shrink_corr(gs, 9 * neff)
        inv0 = np.linalg.inv(np.kron(G, C))
        base = (E / cell[None]).reshape(n, 54)

        def objective(a):
            v = base / np.repeat(np.exp(np.tanh(F) @ a), 9, axis=1)
            P = v @ inv0
            q = np.einsum('ni,ni->n', v, P)
            ld = 18 * (np.tanh(F) @ a).sum(1)
            value = 0.5 * np.sum(w * (q + ld)) + 0.5 * a @ a
            grad = np.einsum('n,nkj,nk->j', w, np.tanh(F), 9 - np.sum((v * P).reshape(n, 6, 9), 2)) + a
            return (value, grad)
        opt = minimize(objective, amp, jac=True, method='L-BFGS-B', bounds=[(-2.0, 2.0)] * 4, options=dict(maxiter=100, ftol=1e-09))
        amp = opt.x
        history.append(dict(iteration=iteration, objective=float(opt.fun), amplitude=amp.tolist(), time_shrinkage=ag, channel_shrinkage=ac, optimizer_success=bool(opt.success)))
    D = np.exp(np.tanh(F) @ amp)[:, :, None] * cell[None]
    inv0 = np.linalg.inv(np.kron(G, C))
    Sinv = inv0[None] / D.reshape(n, 54, 1) / D.reshape(n, 1, 54)
    precision = np.eye(p * 9) / 25.0
    rhs = np.zeros(p * 9)
    for i in range(n):
        precision += w[i] * X[i].T @ Sinv[i] @ X[i]
        rhs += w[i] * X[i].T @ Sinv[i] @ r[i]
    Q = np.linalg.inv(precision)
    beta = Q @ rhs
    return (dict(beta=beta, Q=(Q + Q.T) / 2, cell=cell, G=G, C=C, amp=amp, feature_mean=fm, feature_std=fs), dict(trajectories=n, material_groups=len(unique), effective_groups=float(neff), mean_features=p, history=history, coefficient_prior_variance=25.0, moment_df=float(df), heldout_used=False, calibration_contains_no_sensor_noise=True))

class ErrorLaw:

    def __init__(self, data, sensor, device='cpu'):
        self.t = lambda x: torch.as_tensor(np.array(x), device=device, dtype=torch.float64)
        for (k, v) in data.items():
            setattr(self, k, self.t(v))
        self.sensor = self.t(sensor)

    @torch.no_grad()
    def predict(self, pack, actions, steps):
        ids = torch.as_tensor(actions, device=self.beta.device, dtype=torch.long)
        ts = torch.as_tensor(steps, device=self.beta.device, dtype=torch.long)
        f = (raw_features(pack, actions) - self.feature_mean) / self.feature_std
        (n, k, _) = f.shape
        H = torch.cat((torch.eye(6, device=f.device, dtype=f.dtype)[ts][None].expand(n, -1, -1), torch.eye(5, device=f.device, dtype=f.dtype)[ids // 30, 1:][None].expand(n, -1, -1), f), -1)
        mu = H @ self.beta.reshape(-1, 9)
        scale = self.cell[ts][None] * torch.exp(torch.tanh(f) @ self.amp)[:, :, None]
        base = torch.einsum('kl,ij->kilj', self.G[ts[:, None], ts[None]], self.C).reshape(k * 9, k * 9)
        v = base[None] * scale.reshape(n, k * 9, 1) * scale.reshape(n, 1, k * 9)
        eye = torch.eye(9, device=f.device, dtype=f.dtype)
        X = torch.einsum('nkp,cd->nkcpd', H, eye).reshape(n, k * 9, -1)
        v = v + X @ self.Q @ X.transpose(1, 2)
        s = self.sensor[ids]
        return (mu * s[None], v * s.reshape(1, k * 9, 1) * s.reshape(1, 1, k * 9))
