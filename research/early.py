"""Mixed-depth single-object controllers for the matched and early Newton runs.

The matched model consumes a 216-vector G.T @ y using the whitened observation
operator. Newton models consume the 16-vector extracted by Operators.observed.
"""
from operator import index
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import calibration, smc
from .runtime import ROOT, load_components


def unpack_gram(packed):
    """Restore one symmetric Gram matrix from a packed upper triangle."""
    i, j = np.triu_indices(216)
    gram = np.empty((216, 216))
    gram[i, j] = gram[j, i] = packed
    return gram


class EarlyFilter:
    """SMC for the original 150-action pool with 3 mm and 5 mm depths."""

    def __init__(self, version, seed=12916031, weights=ROOT / "weights"):
        if version not in ("ideal", "direct", "bias", "gravity"):
            raise ValueError("Choose ideal, direct, bias or gravity.")
        self.version = version
        self.engine, self.model, _ = load_components("gravity", weights=weights)
        if version != "gravity":
            with np.load(Path(weights) / f"{version}.npz", allow_pickle=False) as z:
                self.model = SimpleNamespace(**{k: z[k] for k in z.files if k != "planning"})
                self.engine.planning = {"surface": smc.tensor(z["planning"])}
        self.belief = smc.Belief(self.engine, seed)
        self.actions = []
        if version in ("bias", "gravity"):
            self.system = calibration.JointBias(self.model.F, self.model.D)
            self.previous = (np.zeros((216, 216)), np.zeros(216))

    def choose(self, policy="target_ig"):
        if len(self.actions) >= 24:
            raise RuntimeError("The 24-press budget has been exhausted.")
        if policy not in ("target_ig", "field_ig"):
            raise ValueError("Choose target_ig or field_ig.")
        return self.belief.select(policy)

    def update(self, action, observation, sensor=None):
        """Supply a matched statistic or camera coefficients and their sensor covariance."""
        a = index(action)
        if len(self.actions) >= 24 or a not in range(150) or a in self.actions:
            raise ValueError("Expected an unused action within the 24-press budget.")
        y = np.asarray(observation, dtype=float)
        n = 216 if self.version == "ideal" else 16
        if y.shape != (n,) or not np.isfinite(y).all():
            raise ValueError(f"Expected {n} finite coefficients.")
        m = self.model
        if self.version == "ideal":
            if sensor is not None:
                raise ValueError("The ideal model already includes sensor whitening.")
            G, b = unpack_gram(m.gram[a]), y
        else:
            R = m.R[a] if sensor is None else np.asarray(sensor, dtype=float)
            if R.shape != (16, 16) or not np.isfinite(R).all() or not np.allclose(R, R.T):
                raise ValueError("Expected a finite symmetric camera covariance.")
            H = m.H[a]
            if self.version == "direct":
                P = np.linalg.solve(m.D + R, H)
                G, b = H.T @ P, P.T @ (y - m.mu[a])
            else:
                total = self.system.add(a, H, y - m.mu[a], R)
                G, b = total[0] - self.previous[0], total[1] - self.previous[1]
                self.previous = total
        self.belief.advance(a, G, b)
        self.actions.append(a)
        return self.belief.snapshot(None)["probability"]
