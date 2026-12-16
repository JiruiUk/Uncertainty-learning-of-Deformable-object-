"""Extended conditioning of the explicit MPM-minus-emulator discrepancy law."""
import numpy as np
import torch
from scipy.optimize import minimize

from .error import field_features, raw_features, shrink_corr


def material_pack(log_field, weights, domain):
    base = field_features(log_field, weights)
    lower, upper = np.log(np.asarray(domain)/10000)
    exceedance = torch.stack(((lower-log_field.min(1).values).clamp_min(0),
                              (log_field.max(1).values-upper).clamp_min(0)), dim=1)
    return torch.cat((base, exceedance), dim=1)


def features(pack, actions):
    base = raw_features(pack[:, :152], actions)
    return torch.cat((base, pack[:, None, 152:].expand(-1, len(actions), -1)), dim=2)


def fit(residual, inputs, actions, sensor):
    """Same eight GLS/OAS updates as the previous error law, with two more inputs."""
    n, steps, channels = residual.shape
    assert (steps, channels) == (6, 9)
    center = inputs.mean((0, 1))
    spread = inputs.std((0, 1)).clip(min=.05)
    standardized = (inputs-center)/spread
    bounded = np.tanh(standardized)
    H = np.concatenate((np.broadcast_to(np.eye(6), (n, 6, 6)), np.eye(5)[actions//30][:, :, 1:], standardized), axis=2)
    design = np.array([np.kron(h, np.eye(channels)) for h in H])
    y = (residual/sensor).reshape(n, 54)
    cell = np.ones((6, 9))
    G, C = np.eye(6), np.eye(9)
    amplitude = np.zeros(inputs.shape[-1])
    prior_precision = np.eye(design.shape[-1])/25
    df = n-H.shape[-1]/6
    history = []

    def mean_fit():
        scale = np.exp(bounded @ amplitude)[:, :, None]*cell[None]
        d = scale.reshape(n, 54)
        precision = np.linalg.inv(np.kron(G, C))[None]/d[:, :, None]/d[:, None, :]
        weighted = design.transpose(0, 2, 1) @ precision
        Q = np.linalg.inv(prior_precision+(weighted @ design).sum(0))
        beta = Q @ (weighted @ y[:, :, None]).sum(0)[:, 0]
        return beta, (Q+Q.T)/2

    for _ in range(8):
        beta, Q = mean_fit()
        error = (y-design @ beta).reshape(n, 6, 9)
        detrended = error/np.exp(bounded @ amplitude)[:, :, None]
        cell = np.sqrt((np.square(detrended).sum(0)/df).clip(min=1e-10))
        normalized = detrended/cell[None]
        for _ in range(3):
            old_channel_precision = np.linalg.inv(C)
            gs = np.einsum('nki,ij,nlj->kl', normalized, old_channel_precision, normalized)/(9*n)
            cs = np.einsum('nki,kl,nlj->ij', normalized, np.linalg.inv(G), normalized)/(6*n)
            C, channel_shrink = shrink_corr(cs, 6*n-H.shape[-1])
            G, time_shrink = shrink_corr(gs, 9*n)
        base = (error/cell[None]).reshape(n, 54)
        Kinv = np.linalg.inv(np.kron(G, C))

        def objective(a):
            log_scale = bounded @ a
            v = base/np.repeat(np.exp(log_scale), 9, axis=1)
            product = v*(v @ Kinv)
            value = .5*(product.sum()+18*log_scale.sum()+a @ a)
            grad = np.einsum('nkd,nk->d', bounded, 9-product.reshape(n, 6, 9).sum(2))+a
            return value, grad

        fit_scale = minimize(objective, amplitude, jac=True, method='L-BFGS-B',
                             bounds=[(-2, 2)]*len(amplitude), options={'maxiter': 100, 'ftol': 1e-9})
        amplitude = fit_scale.x
        history.append(dict(objective=float(fit_scale.fun), success=bool(fit_scale.success),
                            time_shrinkage=float(time_shrink), channel_shrinkage=float(channel_shrink)))
    beta, Q = mean_fit()
    return dict(beta=beta, Q=Q, cell=cell, G=G, C=C, amp=amplitude, center=center, spread=spread), history


class RecalibratedLaw:
    def __init__(self, data, device='cpu'):
        for key, value in data.items():
            setattr(self, key, torch.as_tensor(value, dtype=torch.float64, device=device))

    @torch.no_grad()
    def predict(self, pack, actions, steps):
        standardized = (features(pack, actions)-self.center)/self.spread
        n, k, _ = standardized.shape
        kw = dict(device=pack.device, dtype=pack.dtype)
        a = torch.as_tensor(actions, device=pack.device)
        t = torch.as_tensor(steps, device=pack.device)
        H = torch.cat((torch.eye(6, **kw)[t][None].expand(n,-1,-1),
                       torch.eye(5, **kw)[a//30, 1:][None].expand(n,-1,-1), standardized), dim=2)
        mean = H @ self.beta.reshape(-1,9)
        unit = self.sensor[a]
        scale = self.cell[t][None]*torch.exp(torch.tanh(standardized) @ self.amp)[:,:,None]*unit[None]
        D = scale.reshape(n, 9*k)
        corr = torch.einsum('kl,ij->kilj', self.G[t[:,None],t[None]],self.C).reshape(9*k,9*k)
        X = torch.einsum('nkp,ij->nkipj',H,torch.eye(9,**kw)).reshape(n,9*k,-1)
        X *= unit.reshape(1,9*k,1)
        cov = corr[None]*D[:,:,None]*D[:,None,:] + X @ self.Q @ X.transpose(1,2)
        return mean*unit[None], cov
