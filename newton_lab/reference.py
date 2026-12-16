"""Verify the calibrated camera, or compare a fresh 0423 path to archived holds."""
import argparse
from pathlib import Path

import numpy as np

from .camera import Readout
from .experiment import BLIND_SEED


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def check(folder=None):
    with np.load(EXAMPLES / "tracks_0423.npz", allow_pickle=False) as f:
        tracks = dict(f)
    with np.load(EXAMPLES / "object_0423.npz", allow_pickle=False) as f:
        actions, observations, x = f["actions"], f["observations"], f["truth_x"]
    np.testing.assert_array_equal(actions, tracks["action_id"])
    r = Readout()
    bank = r.noise_bank(BLIND_SEED, 423)
    err = []
    for i, a in enumerate(actions):
        record = {k: v[i] for k, v in tracks.items()}
        y = r.encode(a, record, bank=bank)["observation"]
        err.append(float(abs(y - observations[i]).max()))
    print(f"Archived holds, 12 presses. Maximum absolute coefficient error {max(err):.3g}")
    np.testing.assert_allclose(err, 0., atol=1e-9)
    if folder is None:
        return
    with np.load(folder / "truth.npz", allow_pickle=False) as f:
        np.testing.assert_allclose(f["x"], x, atol=1e-10, rtol=1e-10)
    import json
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    if (settings["support"] != "bonded" or settings["seed"] != BLIND_SEED
            or settings["object_id"] != 423 or settings["model"] != "delta_h"):
        raise ValueError("Expected a default bonded Delta-H reference run on object 0423.")
    count = settings["presses"]
    print("Action   Joint tracks   RMS pixels   RMS force (N)   RMS coefficients")
    for i, a in enumerate(actions[:count]):
        with np.load(folder / f"press_{i+1:02d}.npz", allow_pickle=False) as f:
            if int(f["action"]) != a:
                raise ValueError(f"Expected reference action {a} at press {i+1}.")
            common = f["visible"] & tracks["visible"][i]
            if not common.any():
                raise ValueError("No common camera tracks.")
            rms = lambda v: float(np.sqrt(np.mean(np.square(v.astype(float)))))
            dy = rms(f["observation"] - observations[i])
            dp = rms((f["displacement"] - tracks["displacement"][i])[common])
            df = rms(f["force_n"] - tracks["force_n"][i])
            print(f"{a:6d} {int(common.sum()):14d} {dp:12.6f} {df:15.6f} {dy:18.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", help="Fresh fixed-path 0423 trial.")
    check(parser.parse_args().folder)
