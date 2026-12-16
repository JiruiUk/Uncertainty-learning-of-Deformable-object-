"""Export one recorded Newton trajectory to a standalone, rotatable HTML viewer."""
import argparse
import json
from pathlib import Path

import numpy as np


def export(folder, press):
    with np.load(folder / "surface.npz", allow_pickle=False) as s:
        fixed = np.flatnonzero(s["fixed"])
        faces, radius = s["faces"], float(s["radius"]) * 1000
    with np.load(folder / f"press_{press:02d}.npz", allow_pickle=False) as q:
        if "vertices" not in q:
            raise ValueError("This run used --compact. Full frames are required for playback.")
        # Keep every sampled frame, with time in physical seconds and positions in mm.
        frames = dict(action=int(q["action"]), press=press,
                      time=q["time_s"].tolist(), normal_force=(q["force"] @ q["contact_normal"]).tolist(),
                      probe=(q["probe"].astype(float) * 1000).tolist(),
                      xyz=(q["vertices"].astype(float) * 1000).tolist(),
                      faces=faces.tolist(), radius=radius, fixed=fixed.tolist())
    template = Path(__file__).with_name("viewer.html.in").read_text(encoding="utf-8")
    data = json.dumps(frames, allow_nan=False, separators=(",", ":"))
    target = folder / f"view_{press:02d}.html"
    target.write_text(template.replace("/*DATA*/null", data), encoding="utf-8")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--press", type=int, choices=range(1, 25), default=1)
    args = parser.parse_args()
    print(export(args.folder, args.press).resolve())
