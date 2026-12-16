"""Compare estimators on the same new measurements without launching a simulator."""
import argparse
import json
from pathlib import Path

import numpy as np

from .experiment import EARLY, MODELS, controller, update, write


def replay(folder, models):
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    rows = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if len(rows) != settings["presses"]:
        raise ValueError("Incomplete contact sequence.")
    if any((m in EARLY) != (settings["model"] in EARLY) for m in models):
        raise ValueError("Keep the same sensor convention. Compare mixed and fixed depth separately.")
    with np.load(folder / "truth.npz", allow_pickle=False) as z:
        x, mask = z["x"], z["mask"]
    results = {}
    for m in models:
        filt = controller(m, settings["seed"], settings["object_id"])
        steps = []
        for j, row in enumerate(rows, 1):
            with np.load(folder / f"press_{j:02d}.npz", allow_pickle=False) as press:
                a = int(press["action"])
                if a != row["action"] or j != row["press"]:
                    raise ValueError("Mismatched contact sequence.")
                stats, _ = update(m, filt, press, a, x, mask)
            steps.append(dict(press=j, action=a, **stats))
        results[m] = steps
    return results


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--models", nargs="+", required=True, choices=MODELS)
    p.add_argument("--save", type=Path, help="Write all press summaries to a new JSON file.")
    args = p.parse_args()
    if args.save and args.save.exists():
        p.error("Output file already exists.")
    torch.set_num_threads(2)
    scores = replay(args.folder, args.models)
    print("Model            AP   Coverage90   RMSE (log E)    Top cell")
    for m, steps in scores.items():
        z = steps[-1]
        ap = "n/a" if z["ap"] is None else f"{z['ap']:.4f}"
        print(f"{m:14} {ap:>6} {z['coverage90']:12.4f} {z['rmse']:14.4f} {z['top_cell']:11}")
    if args.save:
        write(args.save, scores)


if __name__ == "__main__":
    main()
