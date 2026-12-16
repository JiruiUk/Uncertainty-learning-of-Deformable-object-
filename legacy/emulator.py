"""CPU inference with the reduced mechanics, recurrent emulator and direct Newton heads."""
import numpy as np
import torch
from torch import nn
from pathlib import Path
from types import SimpleNamespace
from scipy.linalg import block_diag
from .newton_fit import mean
from .error import ErrorLaw, field_features
from .recalibrated_error import RecalibratedLaw, material_pack

WEIGHTS = Path(__file__).parent / 'weights'

class NonlinearROM:

    def __init__(self, path, device='cpu'):
        with np.load(path, allow_pickle=False) as d:
            self.t = lambda x: torch.as_tensor(np.array(x), device=device, dtype=torch.float64)
            self.W = self.t(d['native_W'])
            self.points = self.t(d['native_points'])
            self.P = self.t(d['P'])
            factors = self.t(d['strain_factors'])
            self.Ke = factors.transpose(1, 2) @ factors
            self.op = self.t(d['op'])
            self.force = self.t(d['force'])
            self.reference = self.t(d['reference'])
            self.rank = int(d['rank'])

    @torch.no_grad()
    def features(self, z, h):
        z = self.t(z) if not isinstance(z, torch.Tensor) else z.double()
        h = self.t(h) if not isinstance(h, torch.Tensor) else h.double()
        logE = native_field(z, h, self.points, self.W)
        m = logE.exp() @ self.P.T
        K = (m @ self.Ke.reshape(len(self.Ke), -1)).reshape(-1, self.rank, self.rank)
        K = (K + K.transpose(1, 2)) / 2
        L = torch.linalg.cholesky(K)
        U = torch.cholesky_solve(self.force[None].expand(len(z), -1, -1), L)
        deform = torch.einsum('aqr,bra->baq', self.op, U)
        compliance = deform[:, :, 0]
        if not bool(torch.isfinite(deform).all()) or bool((compliance <= 0).any()):
            raise ValueError('Invalid nonlinear emulator mechanics')
        return torch.cat(((self.reference[None] / compliance).log()[:, :, None], deform[:, :, 1:] / compliance[:, :, None]), 2)

def native_field(z, h, points, W):
    z = z.double()
    h = h.double()
    c = h[:, 3:6] * 0.03 + h.new_tensor([0, 0, 0.03])
    q = points[None] - c[:, None]
    r = h[:, 6, None] * 0.03 / 2
    mask = (q.abs().amax(-1) < r) & (h[:, 1, None] > 0.5) | (q.square().sum(-1) < r.square()) & (h[:, 2, None] > 0.5)
    return z @ W.T + mask * h[:, 7, None] * np.log(20)

class Emulator(nn.Module):

    def __init__(self, vectors, fmean, fstd, ymean, ystd, native_points, native_W):
        super().__init__()
        for (key, value) in dict(vectors=vectors, fmean=fmean, fstd=fstd, ymean=ymean, ystd=ystd).items():
            self.register_buffer(key, torch.as_tensor(np.array(value), dtype=torch.float32))
        self.register_buffer('native_points', torch.as_tensor(np.array(native_points), dtype=torch.float64))
        self.register_buffer('native_W', torch.as_tensor(np.array(native_W), dtype=torch.float64))
        self.material = nn.Sequential(nn.Linear(len(native_points), 128), nn.Tanh(), nn.Linear(128, 64), nn.Tanh())
        self.cell = nn.GRUCell(87, 128)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 32))

    def code(self, z, h):
        return self.material(native_field(z, h, self.native_points, self.native_W).float())

    def step(self, code, F, a, hidden, k):
        ids = torch.as_tensor(a, device=code.device, dtype=torch.long)
        av = self.vectors[ids]
        av = av[None].expand(len(code), -1) if av.ndim == 1 else av
        raw = torch.cat((code, (F.float() - self.fmean) / self.fstd, av, code.new_full((len(code), 1), k / 6)), 1)
        hidden = self.cell(raw, hidden)
        y = self.head(hidden) * self.ystd + self.ymean
        return (y, hidden)

    def rollout(self, z, h, F, actions):
        code = self.code(z, h)
        hidden = code.new_zeros((len(z), 128))
        ys = []
        for k in range(actions.shape[1]):
            a = actions[:, k]
            f = F[torch.arange(len(z), device=z.device), a]
            (y, hidden) = self.step(code, f, a, hidden, k)
            ys.append(y)
        return (torch.stack(ys, 1), hidden)

def features(p, z, h, F, actions):
    model = p.model
    code = model.code(z, h)
    hidden = code.new_zeros((len(code), model.cell.hidden_size))
    vec = model.vectors[actions]
    local = (F - model.fmean) / model.fstd
    result = []
    for k in range(6):
        if model.cell.input_size != 87:
            raise ValueError('Unregistered history encoder shape')
        state = torch.cat((code, local[:, k], vec[:, k], code.new_full((len(code), 1), k / 6)), dim=1)
        hidden = model.cell(state, hidden)
        result.append(torch.cat((hidden, local[:, k], vec[:, k], local[:, k] * vec[:, k, 9:10]), dim=1))
    return torch.stack(result, dim=1)

def normalize(logw):
    w = torch.softmax(logw, 0)
    if not bool(torch.isfinite(w).all()):
        raise ValueError('Nonfinite nonlinear posterior weights')
    return (w, float(1 / (w * w).sum()))


def arrays(name):
    """Load numeric checkpoint arrays from the local release."""
    with np.load(WEIGHTS / (name + '.npz'), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def network(label='158'):
    """Restore one frozen MPM emulator on CPU."""
    label = str(label)
    if label not in ('initial', '75', '100', '150', '158'):
        raise ValueError('Unknown MPM checkpoint')
    d = arrays('mpm_' + label)
    model = Emulator(*(d[k] for k in ('vectors', 'fmean', 'fstd', 'ymean', 'ystd', 'native_points', 'native_W')))
    model.load_state_dict({k: torch.as_tensor(v) for k, v in d.items()})
    return model.eval()


def training_loss(model, pred, target, actions, sensor_covariance, auxiliary=True):
    """Original sensor-weighted objective on full 32-channel MPM outputs."""
    residual = pred[:, :, 17:26] - target[:, :, 17:26]
    precision = torch.linalg.inv(sensor_covariance).to(residual)[actions]
    chi = torch.einsum('nki,nkij,nkj->nk', residual, precision, residual).mean()
    if not auxiliary:
        return chi
    return chi / 9 + .03 * ((pred - target) / model.ystd).square().mean()


def check_path(actions):
    a = np.asarray(actions)
    if a.shape != (6,) or a.dtype.kind not in 'iu' or (a < 0).any() or (a >= 150).any():
        raise ValueError('Provide six integer action IDs between 0 and 149')
    return a.astype(np.int64)


def predict(X, actions, version='policy'):
    """Direct Newton mean and full 54 x 54 covariance, including observation noise."""
    a = check_path(actions)
    if version in ('depth', 'object'):
        par = arrays('dev450')
        par.update(arrays('corrections'))
        if version == 'depth':
            del par['object_cov']
    elif version in ('pilot', 'dev150', 'dev450', 'policy'):
        par = arrays(version)
    else:
        raise ValueError('Unknown direct Newton head')
    L = np.linalg.cholesky(arrays('sensor')['R'][a])
    offset = par.get('offset', np.zeros((6, 9)))
    expected = mean(par, X) + (L @ offset[:, :, None])[..., 0]
    gain = par.get('depth_scale', np.ones(2))[a % 6 // 3]
    scaled = L * gain[:, None, None]
    D = block_diag(*scaled)
    sensor = block_diag(*L)
    covariance = D @ par['covariance'] @ D.T + sensor @ sensor.T
    if 'object_cov' in par:
        design = scaled.reshape(-1, 9)
        covariance += design @ par['object_cov'] @ design.T
    return expected, covariance


class Forward:
    """Combine the historical numerical blocks for a batch of material candidates."""

    def __init__(self, label='158'):
        self.label = str(label)
        self.model = network(label)
        self.rom = NonlinearROM(WEIGHTS / 'rom.npz')

    @torch.no_grad()
    def evaluate(self, z, actions, h=None, version='policy'):
        """Predict six presses. Return the batch of means and the path covariance."""
        z = torch.as_tensor(z, dtype=torch.float64)
        if z.ndim != 2 or z.shape[1] != 343:
            raise ValueError('Expected log stiffness of shape (batch, 343)')
        if h is None:
            h = torch.zeros(len(z), 8, dtype=torch.float64)
            h[:, 0] = 1
        h = torch.as_tensor(h, dtype=torch.float64)
        if h.shape != (len(z), 8):
            raise ValueError('Expected shape parameters of shape (batch, 8)')
        a = check_path(actions)
        A = torch.as_tensor(a)[None].expand(len(z), -1)
        F = self.rom.features(z, h).float()
        if version == 'mpm':
            pred = self.model.rollout(z, h, F, A)[0][:, :, 17:26]
            return pred.numpy(), block_diag(*arrays('sensor')['R'][a])
        if self.label != '158':
            raise ValueError('The downstream heads use checkpoint 158')
        if version in ('mpm_error', 'mpm_recalibrated'):
            pred = self.model.rollout(z, h, F, A)[0][:, :, 17:26]
            R = arrays('sensor')['R']
            data = arrays('emulator_error')
            weights = torch.as_tensor(data.pop('action_weights'))
            field = native_field(z, h, self.rom.points, self.rom.W)
            if version == 'mpm_error':
                sensor = data.pop('sensor')
                law = ErrorLaw(data, sensor)
                pack = field_features(field, weights)
            else:
                refit = arrays('recalibrated')
                pack = material_pack(field, weights, refit.pop('domain'))
                law = RecalibratedLaw(refit)
            mu, cov = law.predict(pack, a, np.arange(6))
            return (pred + mu).numpy(), cov.numpy() + block_diag(*R[a])
        X = features(self, z, h, F[:, a], A).double().numpy()
        return predict(X, a, version)
