"""Check the December 20 experiments using the public numerical archives."""
import argparse
import csv
import os
from pathlib import Path
from types import SimpleNamespace

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.spatial.distance import cdist

from . import size_analysis as sa, size_design, size_lda, size_summary, volume_score, col_design

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def compare(rows, path):
    """Check each published row including the identities of paired contrasts."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        ref = list(csv.DictReader(f))
    if not rows or len(ref) != len(rows) or set(rows[0]) != set(ref[0]):
        raise ValueError(f"Wrong table dimensions for {path.name}")
    for k in rows[0]:
        observed, expected = [r[k] for r in rows], [r[k] for r in ref]
        if k == "top_mm" or isinstance(observed[0], str):
            if [str(v) for v in observed] != expected:
                raise ValueError(f"Row ordering or identity mismatch in {path.name} / {k}")
        else:
            number = lambda seq: np.asarray([np.nan if v == "" else float(v) for v in seq])
            np.testing.assert_allclose(number(observed), number(expected), rtol=1e-7, atol=1e-8,
                                       equal_nan=True, err_msg=f"{path.name} / {k}")


def inputs():
    w = ROOT / "weights"
    with np.load(w / "gravity.npz", allow_pickle=False) as f:
        model = SimpleNamespace(**{k: f[k] for k in ("D", "F", "R", "mu", "precision", "jp")})
    with np.load(w / "k.npz", allow_pickle=False) as k, np.load(w / "delta_h.npz", allow_pickle=False) as h:
        model.K, model.H = k["K"], h["H"]
    model.actions = np.array(size_design.S)
    return model


def fit_pixels(root, panel, obs, lda):
    """Fit both discriminants from the recorded holds, preserving whole backgrounds."""
    from ..nlpair.pixels import measure
    slots = size_lda.endpoint_slots(panel.slot_order)
    parts = []
    for name in ("holds_00_35.npz", "holds_36_71.npz"):
        with np.load(root / name, allow_pickle=False) as z:
            parts.append((z["displacement"], z["visible"]))
    y, vis = (np.concatenate(data) for data in zip(*parts))
    n = len(slots)
    dense, compact = [], []
    with np.load(ROOT / "weights" / "gravity.npz", allow_pickle=False) as w:
        for t, a in enumerate(size_design.S):
            index, basis, points = w[f"index_{a}"], w[f"basis_{a}"], w["points"]
            cam, node = divmod(index, 720)
            d2 = cdist(points[node], points[node], "sqeuclidean")
            cov = .35**2 * (.8*np.eye(len(index)) + .2*np.exp(-d2/.0002)*(cam[:, None] == cam))
            byrow = np.arange(n)[:, None, None]
            dy, valid = y[byrow, slots, t], vis[byrow, slots, t]
            dense.append((dy[..., cam, node, :], valid[..., cam, node], cov))
            z = []
            for i in range(n):
                rec = measure(y[i, :, t], vis[i, :, t], basis, points, index)
                for key in ("own", "coeff", "R", "gram"):
                    np.testing.assert_allclose(rec[key], getattr(obs, key)[i, t], rtol=1e-7, atol=1e-8)
                z.append(rec["own"][slots[i]])
            z = np.stack(z)
            compact.append((z[..., None], np.ones(z.shape, dtype=bool), w["R"][a]))
    for label, views in (("z", compact), ("dense", dense)):
        m, sd = size_lda.crossfit(views, panel.fold)
        for key, value in (("margin", m), ("sd", sd)):
            np.testing.assert_allclose(value, getattr(lda, label+"_"+key), rtol=1e-7, atol=1e-7)
    print("All 5,184 camera holds and both six-fold discriminants checked.")


def size(pixels=False):
    root = RESULTS / "size"
    panel, obs, lda, check = (sa.load(root / (name + ".npz"))
                              for name in ("specimens", "signals", "lda", "diagnostic"))
    model = inputs()
    for key, value in size_design.generate(model.precision, model.jp).items():
        np.testing.assert_allclose(value, getattr(panel, key), rtol=0, atol=1e-10)
    np.testing.assert_array_equal(panel.actions, obs.actions)
    np.testing.assert_array_equal(panel.x, obs.x)
    np.testing.assert_array_equal(panel.fold, lda.fold)
    np.testing.assert_array_equal(model.actions, lda.actions)
    if pixels:
        fit_pixels(root, panel, obs, lda)
    outputs = sa.signal(panel, obs, model.H[model.actions])
    for label in ("z", "dense"):
        acc, auc = sa.lda_metrics(getattr(lda, label+"_margin"), getattr(lda, label+"_sd"))
        outputs.update({label+"_acc": acc, label+"_auc": auc})
    margins = sa.forward(panel, obs, model, model)
    outputs["forward_log_odds"] = margins
    for name, m in zip(sa.METHODS, margins):
        outputs[name+"_acc"] = (.5 + .5*np.sign(m)*np.array([1, -1])[None, :, None, None, None]).mean((2,4))
    for k, v in outputs.items():
        np.testing.assert_allclose(v, getattr(check, k), atol=1e-7, rtol=1e-7, err_msg=k)
    rows = size_summary.table(SimpleNamespace(depth=panel.depth, fold=panel.fold, **outputs))
    compare(rows, root / "metrics.csv")
    print(f"Size and contrast, {len(rows)} rows checked. Accuracy at 12 presses")
    for r in rows:
        if r["top_mm"] == "all" and r["presses"] == 12 and r["metric"] in ("z_accuracy","dense_accuracy"):
            print(f"  {r['metric']} {r['mean']:.2%} [{r['lo']:.2%}, {r['hi']:.2%}]")


def volume():
    root = RESULTS / "volume"
    with np.load(root / "sensor.npz", allow_pickle=False) as z:
        tables, null = volume_score.calculate(z["factors"], z["G"])
    for name, rows in tables.items():
        compare(rows, root / (name + ".csv"))
    with np.load(root / "permutations.npz", allow_pickle=False) as z:
        np.testing.assert_allclose(null, z["orders"], rtol=1e-8, atol=1e-9)
    print("Volume, all seven decoder tables and 1,999 label permutations checked.")
    for r in tables["paired"]:
        if (r["method"], r["presses"], r["top_mm"], r["metric"], r["contrast"]) == (
                "ridge", 12, 20, "order", "dense-frozen16"):
            print(f"  Dense gain at 20 mm {r['mean']:.2%} [{r['lo']:.2%}, {r['hi']:.2%}]")


def design():
    model = inputs()
    fields = col_design.design(model.precision, model.jp)
    with np.load(RESULTS / "factorial" / "fields.npz", allow_pickle=False) as source:
        for k, v in fields.items():
            np.testing.assert_allclose(v, source[k], rtol=0, atol=1e-10)
    print("Design only. Verified 32 backgrounds, four settings, two repeats and 12 actions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("size", "volume", "design", "all"), nargs="?", default="all")
    parser.add_argument("--pixels", action="store_true", help="Also refit the size classifiers from raw holds.")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use the default Python mode with assertions enabled.")
    if args.pixels and args.study not in ("size", "all"):
        parser.error("--pixels applies to the size study only.")
    if args.study in ("all", "size"):
        size(args.pixels)
    if args.study in ("all", "volume"):
        volume()
    if args.study in ("all", "design"):
        design()


if __name__ == "__main__":
    main()
