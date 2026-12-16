"""Acquire and score the ten-arm December 15 Newton experiment in complete pairs."""
import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research import cigi, hloop_metrics, hloop_route as hr
from .camera import DenseCamera, Readout
from .material import WEIGHTS, blind_panel

PAIR_COUNT = hr.N // 2
U0 = 0.366541856326416  # Mean cell variance in the frozen prior reference.
PHYSICS = ("settle_last", "settle_min_det", "contact_point_m", "contact_normal",
           "direction", "nominal_depth_m", "clear_hover_gap_m")


def pairs():
    return np.random.default_rng([hr.SEED, 1]).permutation(hr.N).reshape(-1, 2)


def models():
    """Both arms retain the same K covariance. Only the response and planner change."""
    from research.runtime import load_components
    engine, world, cov = load_components("k")
    planners, worlds = hr.models(engine, world, cov, WEIGHTS / "delta_h.npz")
    return planners, worlds, cov


def acquire(k, ids, fields, lab, camera, readout, operators):
    """Share one fresh observation across all visits to an object/action pair."""
    bank = [readout.noise_bank(hr.SEED, i) for i in ids]
    visits = {}

    def observe(j, a):
        key = (j, int(a))
        if key not in visits:
            raw, pose = lab.contact(fields[j], a)
            record = camera.measure(raw, pose)
            encoded = readout.encode(a, record, bank=bank[j])
            physics = {name: raw[name] for name in PHYSICS}
            visits[key] = dict(member=j, object_id=ids[j], action_id=a,
                               **physics, **record, **encoded)
        return visits[key]["observation"]

    column = cigi.ranks(hr.N)[0][k]
    result = hr.play(*operators, ids, column, observe)
    rows = [visits[key] for key in sorted(visits)]
    data = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
    return dict(ids=ids, **data, **result)


def validate(z, ids):
    np.testing.assert_array_equal(z["ids"], ids)
    hr.validate(z, ids)
    for key, value in z.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite values in {key}.")
    visits = sorted({(j, int(a)) for arm in hr.ARMS for j in range(2)
                     for a in z[arm + "_actions"][j]})
    n = len(visits)
    np.testing.assert_array_equal(np.column_stack((z["member"], z["action_id"])), visits)
    np.testing.assert_array_equal(z["object_id"], ids[z["member"]])
    np.testing.assert_array_equal(z["observation"], z["clean"] + z["noise"])
    for key, shape in dict(observation=(16,), visible=(2, 720), displacement=(2, 720, 2),
                           settle_last=(4,), hold_time_s=(4,), force_n=(4, 3), probe_m=(4, 3)).items():
        if z[key].shape != (n, *shape):
            raise ValueError(f"Incorrect shape for {key}.")
    seconds, speed, motion, _ = z["settle_last"].T
    if not (np.all((seconds > 0) & (seconds <= 8)) and np.all(speed <= .5)
            and np.all(motion <= .05) and np.all(z["settle_min_det"] > 0)
            and np.allclose(z["nominal_depth_m"], .005, rtol=0, atol=1e-10)):
        raise ValueError("Invalid settlement or press depth.")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def protocol(fields, masks, order):
    """Tie the run to code, parameters, generated materials and pair order."""
    root = WEIGHTS.parent
    files = [WEIGHTS / name for name in ("actions.json", "gravity.npz", "k.npz",
                                         "delta_h.npz", "prior.json", "thresholds.json")]
    here = Path(__file__).resolve().parent
    files += [here / name for name in ("paired.py", "material.py", "camera.py")]
    files += sorted((here / "backend").glob("*.py"))
    files += sorted((root / "research").glob("*.py"))
    return dict(seed=hr.SEED, pairs=PAIR_COUNT, support="bonded", depth_mm=5, steps=12,
                fields=digest(fields.tobytes()), masks=digest(masks.tobytes()),
                order=order.tolist(),
                inputs={p.relative_to(root).as_posix(): digest(p.read_bytes()) for p in files})


def prepare(out, design, environment=None):
    """An omitted environment opens an existing run for CPU-only scoring."""
    manifest = out / "run.json"
    if not manifest.exists():
        if environment is None:
            raise ValueError("No paired run to score. Acquire the full cohort first.")
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise ValueError("Choose an empty output directory for a new run.")
        write_json(manifest, dict(protocol=design, environment=environment))
    old = read_json(manifest)
    if old["protocol"] != design or (environment is not None and old["environment"] != environment):
        raise ValueError("Run inputs or runtime changed. Use a new output directory.")
    return digest(manifest.read_bytes())


def pair_folder(out, k):
    return out / f"pair-{k:03d}"


def commit_pair(out, k, ids, data, run):
    """Publish data and checksum together only after the complete pair validates."""
    validate(data, ids)
    final = pair_folder(out, k)
    with TemporaryDirectory(prefix=".pending-", dir=out) as temp:
        stage = Path(temp) / final.name
        stage.mkdir()
        path = stage / "data.npz"
        np.savez_compressed(path, **data)
        write_json(stage / "receipt.json", dict(run=run, index=k, sha256=digest(path.read_bytes())))
        stage.rename(final)


def load_pair(out, k, ids, run):
    folder = pair_folder(out, k)
    receipt = read_json(folder / "receipt.json")
    path = folder / "data.npz"
    if receipt != dict(run=run, index=k, sha256=digest(path.read_bytes())):
        raise ValueError(f"Invalid run ID, index or checksum for pair {k}.")
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    validate(data, ids)
    return data


def capture(out, design, fields, order, indices):
    from .backend import NewtonLab
    from research import smc
    import torch

    packages = ("numpy", "scipy", "torch", "isaaclab", "warp-lang", "newton")
    env = dict(python=platform.python_version(), device=smc.DEVICE,
               gpu=torch.cuda.get_device_name(0), versions={k: version(k) for k in packages})
    run = prepare(out, design, env)
    pending = []
    for k in indices:
        if pair_folder(out, k).exists():
            load_pair(out, k, order[k], run)
            print(f"Verified pair {k:03d}. Skipping.", flush=True)
        else:
            pending.append(k)
    if not pending:
        return
    readout, operators = Readout(), models()
    with NewtonLab(support="bonded", device="cuda:0") as lab:
        camera = DenseCamera(lab.surface)
        for k in pending:
            ids = order[k]
            print(f"Acquiring pair {k:03d}, objects {ids.tolist()}.", flush=True)
            data = acquire(k, ids, fields[ids], lab, camera, readout, operators)
            commit_pair(out, k, ids, data, run)
            print(f"Saved pair {k:03d} with {len(data['action_id'])} unique contacts.", flush=True)


def analyze(order, fields, masks, read_pair):
    """Assemble in registered pair order. Bootstrap whole pairs in every contrast."""
    data = {}
    for k, ids in enumerate(order):
        pair = read_pair(k, ids)
        np.testing.assert_array_equal(pair["ids"], ids)
        for key, a in pair.items():
            if key.split("_")[0] not in hr.ARMS:
                continue
            if k == 0:
                data[key] = np.empty((hr.N, *a.shape[1:]), dtype=a.dtype)
            data[key][2*k:2*k+2] = a
    cuts = read_json(WEIGHTS / "thresholds.json")["gravity"]
    ids = order.ravel()
    result, vectors = hloop_metrics.analyze(fields[ids], masks[ids], ids, data, cuts, U0)
    for arm in ("OOA", "NNA"):
        vectors[arm + "_choice"] = data[arm + "_choice"]
    # Original calibration gate for the corrected model's three policies.
    coverage, p = {}, {}
    for step, block in result["steps"].items():
        for arm in ("NNA", "NNB", "NR"):
            row = block["arms"][arm]
            key = arm + "_" + step
            coverage[key] = row["coverage"]["mean"]
            if step in ("6", "12"):
                p[key] = row["holm"]
    failures = [k for k, v in coverage.items() if not .85 <= v <= .95]
    rejected = [k for k, v in p.items() if v < .05]
    result.update(coverage_min=min(coverage.values()), coverage_max=max(coverage.values()),
                  holm_min=min(p.values()), coverage_failures=failures, rank_rejections=rejected,
                  calibration_pass=not failures and not rejected)
    return result, vectors


def score(out, design, fields, masks, order):
    run = prepare(out, design)
    missing = [k for k in range(PAIR_COUNT) if not pair_folder(out, k).is_dir()]
    if missing:
        raise ValueError(f"Scoring requires all {PAIR_COUNT} pairs. Missing {len(missing)}, first {missing[0]}.")
    result, vectors = analyze(order, fields, masks, lambda k, ids: load_pair(out, k, ids, run))
    with TemporaryDirectory(prefix=".scores-", dir=out) as temp:
        folder = Path(temp)
        write_json(folder / "result.json", result)
        np.savez_compressed(folder / "vectors.npz", **vectors)
        for name in ("vectors.npz", "result.json"):
            (folder / name).replace(out / name)
    for name in ("delta_A", "A_inference_old_paths", "A_path_new_inference", "G_new", "A_new_random"):
        ap = result["steps"]["12"]["contrasts"][name]["ap"]
        print(f"{name}  AP change {ap['mean']:+.4f}  95% CI {ap['ci95']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, help="Zero-based pair index (default 0)")
    parser.add_argument("--count", type=int, help="Number of consecutive pairs (default 1)")
    parser.add_argument("--score", action="store_true", help="Score all 384 completed pairs on CPU")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with Python assertions enabled for the research checks.")
    if args.score and (args.start is not None or args.count is not None):
        parser.error("--score takes the entire cohort. Omit --start and --count.")
    start = 0 if args.start is None else args.start
    count = 1 if args.count is None else args.count
    if start < 0 or count < 1 or start + count > PAIR_COUNT:
        parser.error(f"Choose a positive count and pair indices in 0..{PAIR_COUNT - 1}.")
    if not args.score:
        os.environ.setdefault("PALPATION_DEVICE", "cuda")
    fields, masks = blind_panel()
    order = pairs()
    design = protocol(fields, masks, order)
    if args.score:
        score(args.out, design, fields, masks, order)
    else:
        capture(args.out, design, fields, order, range(start, start + count))


if __name__ == "__main__":
    main()
