"""Optional fresh Newton acquisition for one of the 24 matched backgrounds."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from .backend import NewtonLab
from .camera import DenseCamera
from research.nlpair.design import validate


def load_inputs(group):
    if group not in range(24):
        raise ValueError("Choose a background in the range 0 through 23.")
    path = Path(__file__).resolve().parents[1]/"results"/"nlpair"/"signals.npz"
    with np.load(path, allow_pickle=False) as f:
        x, actions = f["x"], f["actions"]
    validate(x, actions)
    return x[group], actions[group]


def capture(lab, camera, group, fields, actions, dest):
    """Use the archived material order, independent resets and calibrated camera."""
    if dest.exists():
        raise FileExistsError(dest)
    records = []
    for slot, x in enumerate(fields):
        signature = hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()
        for action in actions:
            raw, pose = lab.contact(x, int(action))
            y = camera.measure(raw, pose)
            y["time_s"] = y.pop("hold_time_s")
            y.update(object_id=17*group+slot, action_id=int(action), material_sha=signature)
            for key in ("contact_point_m", "contact_normal", "direction", "nominal_depth_m",
                        "clear_hover_gap_m", "settle_last", "settle_min_det"):
                if key in raw:
                    y[key] = raw[key]
            records.append(y)
    batch = {k:np.stack([row[k] for row in records]).reshape(17,12,*np.shape(v))
             for k,v in records[0].items()}
    with dest.open("xb") as f:
        np.savez_compressed(f,**batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group",type=int,choices=range(24),required=True)
    parser.add_argument("--out",type=Path,required=True,help="Directory for newly simulated panels.")
    parser.add_argument("--device",default="cuda:0")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to validate the material design.")
    fields, actions = load_inputs(args.group)
    args.out.mkdir(exist_ok=True,parents=True)
    dest = args.out / f"group_{args.group:02d}.npz"
    if dest.exists():
        parser.error(f"{dest} already exists. Choose another destination.")
    print(f"Simulating 204 presses on matched background {args.group}.", flush=True)
    with NewtonLab(support="bonded",device=args.device) as lab:
        capture(lab,DenseCamera(lab.surface),args.group,fields,actions,dest)
    print(f"Saved {dest}")


if __name__ == "__main__":
    main()
