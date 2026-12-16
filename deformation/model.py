"""NumPy access to the archived action models, without a simulator or GPU."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
DEEP = np.flatnonzero(np.arange(150) % 6 >= 3)
CROSSOVER = {"oo", "on", "no", "nn"}
VERSIONS = ("ideal", "direct", "bias", "gravity", "k", "delta_h", "oo", "on", "no", "nn")


def _actions(actions, deep=False):
    a = np.asarray(actions)
    if a.ndim != 1 or not a.size or a.dtype.kind not in "iu":
        raise ValueError("Supply a nonempty vector of integer action IDs.")
    if (a < 0).any() or (a >= 150).any() or np.unique(a).size != a.size:
        raise ValueError("Expected distinct actions in [0, 149].")
    if deep and not np.isin(a, DEEP).all():
        raise ValueError("This calibration only covers the 75 actions at 5 mm.")
    return a.astype(int)


def _field(x):
    v = np.asarray(x, dtype=float)
    if v.shape != (216,) or not np.isfinite(v).all():
        raise ValueError("Expected 216 finite log(E / 10000 Pa) values.")
    return v


def _observed(y, size):
    y = np.asarray(y, dtype=float)
    if y.shape != (size, 16) or not np.isfinite(y).all():
        raise ValueError(f"Expected {size} rows of 16 finite displacement features.")
    return y


def ideal_information(action):
    """Return G.T @ G for the matched, whitened FEM contact operator.

    Its visible channel count varies by action. The matrix acts in stiffness
    space and must not be treated as a 16-channel Newton displacement model.
    """
    a = _actions([action])[0]
    with np.load(WEIGHTS / "ideal.npz", allow_pickle=False) as f:
        values = f["gram"][a]
    gram = np.empty((216, 216))
    i, j = np.triu_indices(216)
    gram[i, j] = gram[j, i] = values
    return gram


@dataclass
class ObservationModel:
    """Model for a chosen ordered set of Newton actions.

    mean = intercept + H @ x. Covariance uses contact-major, then channel
    order. R is already included. The first two indices of H are action and
    channel, the final index addresses a 6 by 6 by 6 stiffness field.
    """

    version: str
    actions: np.ndarray
    intercept: np.ndarray
    H: np.ndarray
    covariance: np.ndarray

    def predict(self, x):
        return self.intercept + self.H @ _field(x)

    def conditional_prediction(self, x, past):
        """Mean and covariance of the last press given all earlier readings."""
        y = _observed(past, len(self.actions) - 1)
        mu = self.predict(x)
        C = self.covariance
        if len(mu) == 1:
            return mu[0], C.copy()
        P, B = C[:-16, :-16], C[:-16, -16:]
        transfer = np.linalg.solve(P, B).T
        mean = mu[-1] + transfer @ (y - mu[:-1]).ravel()
        conditional = C[-16:, -16:] - transfer @ B
        return mean, (conditional + conditional.T) / 2

    def log_likelihood(self, x, observations):
        """Joint log density of a complete path, including the normalisation."""
        y = _observed(observations, len(self.actions))
        residual = (y - self.predict(x)).ravel()
        L = np.linalg.cholesky(self.covariance)
        z = np.linalg.solve(L, residual)
        return float(-0.5 * (z @ z + z.size * np.log(2 * np.pi)) - np.log(L.diagonal()).sum())


def load_model(version="delta_h", actions=DEEP):
    """Load an action subset, preserving slice order and off-diagonal blocks."""
    if version == "ideal":
        raise ValueError("Use ideal_information(action) for the FEM baseline.")
    if version not in VERSIONS:
        raise ValueError(f"Unknown version {version!r}. Choose from {VERSIONS}.")
    limited = version in {"k", "delta_h"} | CROSSOVER
    a = _actions(actions, deep=limited)
    base = version if version in ("direct", "bias") else "gravity"
    new_h = version in ("delta_h", "no", "nn")
    with np.load(WEIGHTS / (base + ".npz"), allow_pickle=False) as f:
        intercept = f["mu"][a]
        if not new_h:
            H = f["H"][a]
        if version not in CROSSOVER:
            F = f["F"][a].reshape(len(a) * 16, -1)
            D, R = f["D"], f["R"][a]
    if new_h:
        with np.load(WEIGHTS / "delta_h.npz", allow_pickle=False) as f:
            H = f["H"][a]  # The saved array already contains the correction.
    if limited:
        idx = (16 * np.searchsorted(DEEP, a)[:, None] + np.arange(16)).ravel()
    if version in CROSSOVER:
        with np.load(WEIGHTS / "hcov.npz", allow_pickle=False) as f:
            C = f[version[1].upper()][np.ix_(idx, idx)]
    else:
        independent = np.kron(np.eye(len(a)), D)
        C = F @ F.T + independent
        if limited:
            with np.load(WEIGHTS / "k.npz", allow_pickle=False) as f:
                C += float(f["weight"]) * (f["K"][np.ix_(idx, idx)] - independent)
        for j, block in enumerate(R):
            rows = slice(j * 16, j * 16 + 16)
            C[rows, rows] += block
    return ObservationModel(version, a, intercept, H, (C + C.T) / 2)

