"""Audit all three studies, refit the readouts or replay one object's posterior."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import numpy as np

from . import DATA, force_fit, force_score, joint, scale


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def audit_force():
    root = DATA / "force"
    with TemporaryDirectory() as tmp:
        for filename in ("predictions.npz", "seal.json"):
            shutil.copyfile(root / filename, Path(tmp) / filename)
        decision = force_score.score(tmp)
        rows = read(Path(tmp) / "metrics.csv")
    reference = read(root / "metrics.csv")
    assert len(rows) == len(reference) == 536
    for a, b in zip(rows, reference):
        for key in a:
            if key in ("mean", "low", "high", "adjusted_low", "adjusted_high") and a[key]:
                np.testing.assert_allclose(float(a[key]), float(b[key]), rtol=1e-8, atol=1e-9)
            else:
                assert a[key] == b[key]
    expected = json.loads((root / "decision.json").read_text())
    assert [v["supported"] for v in decision["primary"]] == [v["supported"] for v in expected["primary"]]
    print("Force controls verified against all 536 estimates and paired intervals.")


def audit_scale():
    root = DATA / "scale"
    records = read(root / "objects.csv")
    with np.load(DATA / "joint/data.npz", allow_pickle=False) as z:
        pairs, s = z["pairs"], z["x"].mean(1)
    w = scale._bootstrap(pairs)
    groups = {}
    for row in records:
        groups.setdefault((row["step"], row["arm"]), []).append(row)
    table = {}
    for idx, rows in groups.items():
        np.testing.assert_array_equal([int(q["i"]) for q in rows], np.arange(512))
        np.testing.assert_allclose([float(q["s_true"]) for q in rows], s)
        values = {key: np.array([float(q[key] or "nan") for q in rows])
                  for key in list(rows[0])[7:] if any(q[key] for q in rows)}
        table[idx] = scale.estimates(values, w, s)
    results = []
    for name in ("summary", "changes"):
        for row in read(root / (name + ".csv")):
            step, arm, metric = row["step"], row["arm"], row["metric"]
            first, *other = arm.split("-")
            values = table[step, first][metric]
            if other:
                values = values - table[step, other[0]][metric]
            obs = [values[0], *np.percentile(values[1:], [2.5, 97.5])]
            np.testing.assert_allclose(obs, [float(row[k]) for k in ("mean", "low", "high")],
                                       rtol=1e-7, atol=1e-8, err_msg=str((step, arm, metric)))
            results.append(dict(step=int(step), arm=arm, metric=metric, mean=obs[0], low=obs[1], high=obs[2]))
    summary = json.loads((root / "summary.json").read_text())
    assert scale.decide(results, []) == summary["local_diagnostics"]
    assert not summary["registered_reproduction_pass"] and abs(summary["control"][-1]["ap_delta"]) > .002
    print(f"Verified {len(results)} scale estimates and differences. AP reproduction and calibration failed.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("verify", "joint", "force", "replay"), default="verify", nargs="?")
    p.add_argument("--out", type=Path, help="New output directory for a refit or replay")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    p.add_argument("--object", type=int, default=0, help="Object index, 0 to 511")
    a = p.parse_args()
    if not __debug__:
        p.error("Enable assertions for the research checks.")
    if a.task != "verify" and (not a.out or a.out.exists()):
        p.error("Use --out with a new directory.")
    if a.object not in range(512):
        p.error("Object index must be between 0 and 511.")
    if a.task == "verify":
        data, report, _ = scale.design()
        registered = json.loads((DATA / "scale/training.json").read_text())
        for row, ref in zip(report, registered):
            np.testing.assert_allclose(row["loss"], ref["loss"], atol=1e-8)
            assert row["ridge"] == ref["ridge"]
        print(f"Refitted {len(report)} conditional sensor laws on {len(data['Z'])} objects.")
        audit_scale()
        audit_force()
    elif a.task == "joint":
        joint.run(DATA / "joint", a.out, a.workers)
    elif a.task == "force":
        force_fit.run(a.out, a.workers)
        force_score.score(a.out)
    else:
        import torch
        torch.set_num_threads(2)
        data, _, _ = scale.design()
        a.out.mkdir(parents=True, exist_ok=False)
        for arm in scale.ARMS:
            rows = scale.replay(data, a.object, arm)
            np.savez_compressed(a.out / f"{a.object:03d}_{arm}.npz", **rows)
            print(arm, "mean log stiffness after 12 presses", float(rows["mean"][-1].mean()))


if __name__ == "__main__":
    main()
