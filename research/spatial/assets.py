"""Load only the published reference tensors for this fixed contact schedule."""
from pathlib import Path
import json
from types import SimpleNamespace
import numpy as np

from .fit import S

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/spatial"
SIZE = ROOT / "results/size"
WEIGHTS = ROOT / "weights"


def assets():
    with np.load(WEIGHTS/"gravity.npz", allow_pickle=False) as f:
        model = SimpleNamespace(actions=np.array(S), **{k:f[k] for k in ("mu","R","D","F")})
        prior = SimpleNamespace(**{k:f[k] for k in ("root","precision","jp","hp")})
    with np.load(WEIGHTS/"delta_h.npz", allow_pickle=False) as f:
        model.H = f["H"]
    with np.load(WEIGHTS/"k.npz", allow_pickle=False) as f:
        model.K = f["K"]
        if float(f["weight"]) != .5:
            raise ValueError("Expected the frozen cross-contact weight.")
    with np.load(DATA/"fit.npz", allow_pickle=False) as f:
        params = dict(f)
    return model, prior, params


def config():
    return json.loads((WEIGHTS/"prior.json").read_bytes())
