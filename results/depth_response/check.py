"""Check the archived depth study with NumPy and the released model weights."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from deformation import DEEP, load_model


def rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_response():
    """Recompute signed gains and compare input sequences to the release weights."""
    records = rows("response.csv")
    groups = {int(r["group"]): tuple(int(r[k]) for k in ("far", "large", "tier", "depth_mm"))
              for r in records}
    if len(set(groups.values())) != 24 or len(records) != 576:
        raise ValueError("Incomplete design")
    index = np.array(sorted(groups, key=groups.get)).reshape(12, 2)
    with np.load(HERE / "tri.npz") as f, np.load(HERE / "readings.npz") as g:
        x, actions = f["x"], f["seq"]
        panels = {"own": f["Y"], "common": f["common"]}
        inputs = g["inputs"]
        np.testing.assert_array_equal(actions, g["seq"])
        np.testing.assert_array_equal(panels["own"][:, 0], inputs[:, 0])

    checks = {}
    for version, label in [("k", "O"), ("delta_h", "N")]:
        model = load_model(version)
        for i, seq in enumerate(actions):
            ids = np.searchsorted(DEEP, seq)
            np.testing.assert_array_equal(DEEP[ids], seq)
            idx = (16 * ids[:, None] + np.arange(16)).ravel()
            H = model.H[ids].reshape(192, 216)
            covariance = model.covariance[np.ix_(idx, idx)]
            for mask, y in panels.items():
                for placement, j, b in [("A", 1, 0), ("B", 2, 0), ("AB", 1, 2)]:
                    q = H @ (x[i, j] - x[i, b])
                    d = (y[i, j] - y[i, b]).ravel()
                    for step in [6, 12]:
                        n = 16 * step
                        w = np.linalg.solve(covariance[:n, :n], q[:n])
                        alpha = (w @ d[:n]) / (w @ q[:n])
                        checks[step, mask, label, placement, i] = alpha
                    if (mask, label, b) == ("own", "N", 0):
                        branch = 1 + 3 * (j - 1)
                        np.testing.assert_array_equal(y[i, j], inputs[i, branch])
                        for k, scale in [(1, 1.0), (2, alpha)]:
                            np.testing.assert_allclose(inputs[i, branch + k].ravel(),
                                                       y[i, 0].ravel() + scale*q, atol=1e-9)
    for r in records:
        key = int(r["step"]), r["mask"], r["H"], r["placement"], int(r["group"])
        np.testing.assert_allclose(checks.pop(key), float(r["alpha"]), rtol=1e-8, atol=1e-9)
    if checks:
        raise ValueError("Missing response records")
    print(f"Rebuilt {len(records)} gains and validated the seven replay branches.")
    return index


def check_statistics(index):
    """Resample complete design cells, matched SMC seeds, and intact object pairs."""
    protocol = json.loads((HERE / "study.json").read_text(encoding="utf-8"))
    report = json.loads((HERE / "result.json").read_text(encoding="utf-8"))
    rows_by_key = {}
    for r in rows("effects.csv"):
        key = r["study"], r["step"], r["arm"], r["field"], r["condition"]
        values = [float(r[k]) for k in ("mean", "low", "high", "loo_min", "loo_max") if r[k]]
        if key in rows_by_key:
            raise ValueError(f"Duplicate row {key}")
        rows_by_key[key] = values
    count = len(rows_by_key)

    def verify(key, data, draws, leave_out=True):
        mean = data.mean(axis=0)
        estimates = [mean, *np.percentile(draws, [2.5, 97.5], axis=0)]
        if leave_out:
            loo = (data.sum(axis=0) - data) / (len(data) - 1)
            estimates.extend([loo.min(axis=0), loo.max(axis=0)])
        np.testing.assert_allclose(estimates, rows_by_key.pop(key), atol=2e-10, rtol=1e-8,
                                   err_msg=str(key))

    n = protocol["draws"]
    rng = np.random.default_rng(protocol["bootstrap"])
    cells = rng.integers(12, size=(n, 12))
    repetitions = rng.integers(8, size=(n, 12, 2, 8))
    batches = []
    for j in range(2):
        offsets = (8*cells[..., None] + repetitions[:, :, j, :] + np.arange(n)[:, None, None]*96)
        batches.append(np.bincount(offsets.ravel(), minlength=n*96).reshape(n, 96)/96)
    for filename in ["response", "twin"]:
        with np.load(HERE / (filename + ".npz")) as f:
            keys = list(f.files)
            columns = [f[k] for k in keys]
        if filename == "response":
            data = np.column_stack(columns)[index]
            draws = [w.reshape(n, 12, 8).sum(axis=2) @ data[:, j] for j, w in enumerate(batches)]
        else:
            by_seed = np.stack(columns, axis=-1)[index]
            data = by_seed.mean(axis=2)
            draws = [w @ by_seed[:, j].reshape(96, -1) for j, w in enumerate(batches)]
        for condition in ["surface", "deep", "depth", "all"]:
            def combine(a, b):
                return {"surface": a, "deep": b, "depth": b-a, "all": (a+b)/2}[condition]

            v = combine(data[:, 0], data[:, 1])
            b = combine(*draws)
            for i, k in enumerate(keys):
                if filename == "response":
                    step, study, arm, field = k.split("_", 3)
                else:
                    step, arm, field = k.split("_", 2)
                    study = "twin"
                verify((study, step, arm, field, condition), v[:, i], b[:, i])

    with np.load(HERE / "natural.npz") as f:
        mixed = f["mixed"]
        np.testing.assert_array_equal(np.sort(f["order"]), np.arange(768))
        keys = [k for k in f.files if k not in ("mixed", "order")]
        raw = np.column_stack([f[k] for k in keys])
    np.testing.assert_equal(mixed.sum(), report["natural"]["counts"]["mixed"])
    seed = report["natural"]["seed"]
    pairs = np.random.default_rng(seed).integers(384, size=(n, 384))
    w = np.stack([np.bincount(r, minlength=384) for r in pairs])[:, np.flatnonzero(mixed)//2]
    replicates = (w / w.sum(axis=1, keepdims=True)) @ raw
    for i, k in enumerate(keys):
        step, path, arm, rest = k.split("_", 3)
        field, region = rest.rsplit("_", 1)
        verify((path, step, arm, field, region), raw[:, i], replicates[:, i], leave_out=False)
    if rows_by_key:
        raise ValueError(f"Unverified rows {len(rows_by_key)}")
    print(f"Rebuilt {count:,} estimates, their bootstrap intervals and all reported leave-one-out ranges.")


if __name__ == "__main__":
    check_statistics(check_response())
