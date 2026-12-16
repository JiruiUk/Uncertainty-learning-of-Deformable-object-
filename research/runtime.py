"""CPU-friendly entry point for the two original SMC chains and S0 planner.

A fixed-path replay consumes only an action ID and 16 compressed camera features
at each update. The choice routine does not access recordings or truth arrays.
"""
import argparse
import json
from operator import index
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import blind_contact as bc
from . import cigi, hloop_route, smc

ROOT = Path(__file__).resolve().parents[1]
SEED_0423 = hloop_route.SEED + 100000 + 20 * 423
FIXED_PATH = ("oo", "on", "no", "nn")
VERSIONS = ("gravity", "k", "delta_h") + FIXED_PATH


def load_components(version="delta_h", covariance=None, weights=ROOT / "weights"):
    """Read only model parameters. Return the SMC inputs, mean model and error law."""
    if version not in VERSIONS:
        raise ValueError(f"Choose a version from {VERSIONS}.")
    weights = Path(weights)
    if version in FIXED_PATH:
        if covariance is not None:
            raise ValueError("A crossed configuration already specifies the covariance.")
        with np.load(weights / "hcov.npz", allow_pickle=False) as fitted:
            covariance = fitted[version[1].upper()]
        version = "delta_h" if version[0] == "n" else "k"
    with np.load(weights / "gravity.npz", allow_pickle=False) as z:
        world = SimpleNamespace(**{k: z[k] for k in ("mu", "H", "F", "D", "R")})
        prior = SimpleNamespace(jp=z["jp"], hp=z["hp"])
        engine = SimpleNamespace(
            study=prior,
            logdet=z["logdet"],
            config=json.loads((weights / "prior.json").read_text(encoding="utf-8-sig")),
            **{k: torch.as_tensor(z[k], device=smc.DEVICE)
               for k in ("root", "precision", "eye", "lut")},
        )
        planning = z["planning"]
    if version == "delta_h":
        with np.load(weights / "delta_h.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["control"], planning)
            world.H, planning = z["H"], z["planning"]
    engine.planning = {"surface": torch.as_tensor(planning, device=smc.DEVICE)}
    if covariance is not None:
        # H-covariance crossover: the supplied joint covariance already includes R.
        C = np.array(covariance, dtype=np.float64, copy=True)
        if C.shape != (1200, 1200) or not np.isfinite(C).all() or not np.allclose(C, C.T):
            raise ValueError("Expected a finite, symmetric 1200 x 1200 covariance.")
        np.linalg.cholesky(C)
    elif version == "gravity":
        C = bc.joint(world)
    else:
        with np.load(weights / "k.npz", allow_pickle=False) as z:
            C = bc.joint(world, z["K"], float(z["weight"]))
    return engine, world, C


class Filter:
    """One object with two 2048-particle SMC chains and an independent planning RNG."""

    def __init__(self, engine, world, covariance, seed):
        self.state = smc.FormalBelief(engine, int(seed))
        self.scorer = cigi.Planner(engine, world, covariance)
        self.world, self.covariance = world, covariance
        self.actions, self._observations = [], []

    def probabilities(self):
        """Return the 216 inclusion probabilities, without reading ground truth."""
        return self.state.snapshot(None)["probability"]

    def choose(self, mode="S0"):
        """Propose an unused 5 mm action. Each call draws fresh planning samples."""
        if len(self.actions) >= 12:
            raise RuntimeError("The 12-press budget has been exhausted.")
        if mode not in cigi.MODES:
            raise ValueError(f"Choose a planner from {cigi.MODES}.")
        action, _ = self.scorer.select(self.state, mode, self.actions)
        return action

    def update(self, action, observation):
        """Apply the likelihood for a single press, conditional on the history."""
        action = index(action)
        if len(self.actions) >= 12:
            raise RuntimeError("The 12-press budget has been exhausted.")
        if action not in bc.DEEP or action in self.actions:
            raise ValueError("Expected an unused 5 mm action ID.")
        y = np.asarray(observation, dtype=np.float64)
        if y.shape != (16,) or not np.isfinite(y).all():
            raise ValueError("Expected 16 finite camera coefficients.")
        seq = self.actions + [action]
        centered = self._observations + [y - self.world.mu[action]]
        h, v, S = bc.innovation(self.covariance, seq, self.world.H[seq], np.stack(centered))
        self.state.advance(action, *bc.increment(h, v, S))
        self.actions, self._observations = seq, centered
        return self.probabilities()


def make_filter(version="delta_h", covariance=None, seed=SEED_0423, weights=ROOT / "weights"):
    """Construct an independent posterior for an object. Use a distinct seed per object."""
    return Filter(*load_components(version, covariance, weights), seed)


def main():
    parser = argparse.ArgumentParser(description="Replay the real archived action sequence from simulated object 0423.")
    parser.add_argument("--version", choices=VERSIONS, default="delta_h")
    parser.add_argument("--steps", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--suggest", action="store_true", help="Also score the next unused actions, without following those proposals.")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.suggest and args.version in FIXED_PATH:
        parser.error("The covariance crossover is a fixed-path study. Omit --suggest.")
    torch.set_num_threads(args.threads)
    model = make_filter(args.version)
    with np.load(ROOT / "examples" / "object_0423.npz", allow_pickle=False) as log:
        # Avoid even loading the reference posterior or evaluation labels.
        actions, observations = log["actions"], log["observations"]
    print(f"Version {args.version} | device {smc.DEVICE} | fixed archived path")
    for i in range(args.steps):
        proposed = f" | proposed {model.choose():03d}" if args.suggest else ""
        p = model.update(actions[i], observations[i])
        print(f"Press {i+1:2d} | observed {actions[i]:03d} | most probable voxel {p.argmax():3d}"
              f" | probability {p.max():.4f}{proposed}", flush=True)


if __name__ == "__main__":
    main()
