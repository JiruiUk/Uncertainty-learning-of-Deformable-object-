"""Capture new repeated 2 x 2 panels using the public Newton backend. No archived outcomes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from . import col_design, col_mesh, col_score, col_sensor

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "results" / "factorial"


def read_inputs():
    with np.load(INPUT / "fields.npz", allow_pickle=False) as z:
        fields = dict(z)
    col_design.validate(**fields)
    with np.load(INPUT / "mesh.npz", allow_pickle=False) as z:
        rows, audit = col_mesh.geometry(fields, **dict(z))
    return fields, rows, audit


def digest(data):
    return hashlib.sha256(data).hexdigest()


def record_block(lab, camera, x, actions):
    records = []
    for slot, field in enumerate(x):
        for a in actions:
            raw, pose = lab.contact(field, int(a))
            saved = camera.measure(raw, pose)
            for key in ("settle_last", "settle_min_det", "clear_hover_gap_m", "nominal_depth_m",
                        "contact_point_m", "contact_normal", "direction"):
                saved[key] = raw[key]
            records.append(saved)
        print(f"  Slot {slot+1}/8 complete", flush=True)
    return {k: np.stack([r[k] for r in records]).reshape(len(x), len(actions), *np.shape(v))
            for k, v in records[0].items()}


def load_block(path, fields, i):
    if digest(path.read_bytes()) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError(f"Checksum mismatch in {path}")
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    np.testing.assert_array_equal(fields["x"][i], data.pop("x"))
    np.testing.assert_array_equal(fields["actions"], data.pop("actions"))
    if (data["displacement"].shape != (8, 12, 2, 720, 2) or data["visible"].shape != (8,12,2,720)
            or not all(np.isfinite(v).all() for v in data.values())
            or not np.all(data["nominal_depth_m"] == .005)
            or data["settle_min_det"].min() <= 0 or data["clear_hover_gap_m"].min() < .002):
        raise ValueError("Incomplete or invalid Newton block.")
    return data


def capture(folder, fields, blocks):
    from newton_lab.backend import NewtonLab
    from newton_lab.camera import DenseCamera
    folder.mkdir(parents=True, exist_ok=True)
    with NewtonLab(support="bonded") as lab:
        camera = DenseCamera(lab.surface)
        for i in range(blocks):
            path = folder / f"block_{i:02d}.npz"
            if path.exists():
                load_block(path, fields, i)
                print(f"Verified block {i}. Skipping.")
                continue
            print(f"Starting block {i}", flush=True)
            x, actions = fields["x"][i], fields["actions"]
            records = record_block(lab, camera, x, actions)
            pending = path.with_suffix(".part")
            with pending.open("wb") as f:
                np.savez_compressed(f, x=x, actions=actions, **records)
            path.with_suffix(".sha256").write_text(digest(pending.read_bytes())+"\n")
            pending.replace(path)
            load_block(path, fields, i)


def score(folder, fields, rows, audit):
    G = np.empty((32, 12, 2, 8, 8))
    with np.load(ROOT / "weights" / "gravity.npz", allow_pickle=False) as z:
        params = [(z["points"], z[f"index_{a}"], z[f"basis_{a}"], z["R"][a])
                  for a in fields["actions"]]
    for i, order in enumerate(fields["slots"]):
        data = load_block(folder / f"block_{i:02d}.npz", fields, i)
        for t, config in enumerate(params):
            G[i,t], _ = col_sensor.gram(data["displacement"][order,t],
                                       data["visible"][order,t], *config)
    summary, blocks, tests, decision = col_score.tables(G, fields["top"], fields["center"])
    out = folder / "analysis"
    out.mkdir(exist_ok=False)
    np.savez_compressed(out / "moments.npz", G=G, top=fields["top"], center=fields["center"])
    for name, table in (("geometry", rows), ("summary", summary), ("backgrounds", blocks),
                        ("interaction", tests)):
        with (out / (name + ".csv")).open("x", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=tuple(table[0]))
            w.writeheader()
            w.writerows(table)
    for name, obj in (("geometry", audit), ("decision", decision)):
        (out / (name+".json")).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--blocks", type=int, choices=range(1, 33), help="Capture this many blocks from the start.")
    group.add_argument("--score", action="store_true", help="Analyze all 32 completed blocks.")
    args = p.parse_args()
    if not __debug__:
        p.error("Enable Python assertions.")
    panel, geometry, summary = read_inputs()
    if args.score:
        score(args.out, panel, geometry, summary)
    else:
        capture(args.out, panel, args.blocks)
