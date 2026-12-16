"""One fresh object, a Newton sensor and either a fixed or an adaptive policy."""
import argparse
import json
from importlib.metadata import version as installed
from pathlib import Path

import numpy as np

from research.archive_ranking import ap
from research.blind_contact import DEEP
from .backend import NewtonLab, SUPPORTS
from .camera import DenseCamera, Readout
from .material import MODES, blind_panel, gravity_panel, make_material

EARLY = ("direct", "bias", "gravity_mixed")
CROSS = ("oo", "on", "no", "nn")
MODELS = EARLY + ("gravity", "k", "delta_h") + CROSS
BOUNDARY_SEED = 12973041
BLIND_SEED = 13710101


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path, help="New directory for this run.")
    p.add_argument("--support", choices=tuple(SUPPORTS), help="Default is bonded under gravity.")
    p.add_argument("--material", choices=MODES + ("blind", "boundary"), default="multiple")
    p.add_argument("--object-id", type=int, help="Index in the blind or boundary panel.")
    p.add_argument("--seed", type=int, help="Trial seed for material, policy and sensor streams.")
    p.add_argument("--model", choices=MODELS, help="Default follows the support condition.")
    path = p.add_mutually_exclusive_group()
    path.add_argument("--actions", type=int, nargs="+", help="Explicit zero-based actions in order.")
    path.add_argument("--policy", choices=("ig", "random"), help="Default is information gain.")
    p.add_argument("--presses", type=int, help="Default is one, or the length of --actions.")
    p.add_argument("--capture-only", action="store_true", help="Measure a fixed or random path without SMC.")
    p.add_argument("--compact", action="store_true", help="Omit full trajectories but keep tracks.")
    p.add_argument("--device", default="cuda:0", help="CUDA device for Newton.")
    args = p.parse_args(argv)
    if args.material in ("blind", "boundary"):
        count = 768 if args.material == "blind" else 8
        if args.object_id not in range(count):
            p.error(f"{args.material} requires --object-id in 0..{count-1}")
    elif args.object_id is not None:
        p.error("--object-id requires --material blind or boundary")
    else:
        args.object_id = 423 if args.material == "0423" else 0
    if args.seed is None:
        args.seed = BOUNDARY_SEED if args.material == "boundary" else BLIND_SEED
    if args.seed not in range(2**32):
        p.error("Use an unsigned 32-bit seed.")
    if args.support is None:
        args.support = "zero_g" if args.model in ("direct", "bias") or (
            args.model is None and args.material == "boundary") else "bonded"
    if args.model is None:
        args.model = "delta_h" if args.support == "bonded" else "bias"
    mixed = args.model in EARLY
    limit = 24 if mixed else 12
    if args.presses is None:
        args.presses = len(args.actions) if args.actions else 1
    if args.presses not in range(1, limit + 1):
        p.error(f"Choose between 1 and {limit} presses for this model.")
    if args.actions:
        args.policy = "fixed"
        if len(set(args.actions)) != len(args.actions) or len(args.actions) != args.presses:
            p.error("Supply exactly one distinct action per press.")
        if not all(a in (range(150) if mixed else DEEP) for a in args.actions):
            p.error("Check action IDs and depth. Current models require 5 mm actions.")
    if args.policy is None:
        args.policy = "random" if args.capture_only or args.model in CROSS else "ig"
    if args.policy == "ig" and (args.capture_only or args.model in CROSS):
        p.error("Capture-only runs and covariance crossovers require fixed or random actions.")
    if args.out.exists():
        p.error(f"{args.out} already exists. Use a new output directory.")
    return args


def material(args):
    if args.material == "blind":
        x, mask = blind_panel()
    elif args.material == "boundary":
        x, mask = gravity_panel(8, 4, BOUNDARY_SEED, candidates=24)
    else:
        return make_material(args.material, args.seed)
    return x[args.object_id], mask[args.object_id]


def schedule(args):
    if args.policy == "ig":
        return None
    if args.policy == "fixed":
        return args.actions
    mixed = args.model in EARLY
    rng = np.random.default_rng([args.seed, 5 if mixed else 2, args.object_id])
    # Generate the full path so all shorter budgets share its prefix.
    return rng.choice(150 if mixed else DEEP, 24 if mixed else 12, replace=False)[:args.presses]


def controller(model, seed, i):
    if model in EARLY:
        from research.early import EarlyFilter
        version = "gravity" if model == "gravity_mixed" else model
        return EarlyFilter(version, seed=seed + 5000 + 10*i)
    from research.runtime import make_filter
    return make_filter(model, seed=seed + 100000 + 20*i)


def score(state, prob, x, mask):
    """Use the independent reporting RNG. Truth never enters the controller."""
    from research.blind_route import record
    from research.smc import sample_sparse
    diag = record(state, sample_sparse, 0)
    lo, hi = diag["bounds"].transpose(1, 0, 2)
    stats = dict(top_cell=int(prob.argmax()), max_probability=float(prob.max()),
                 ap=float(ap(mask[None], prob[None])[0]) if mask.any() else None,
                 coverage90=float(((lo <= x) & (x <= hi)).mean()),
                 mean_width=float((hi - lo).mean()),
                 rmse=float(np.sqrt(np.mean((diag["mean"] - x)**2))))
    return stats, dict(probability=prob, mean=diag["mean"], bounds=diag["bounds"])


def update(model, filt, reading, a, x, mask):
    if model in EARLY:
        p = filt.update(a, reading["observation"], sensor=reading["sensor"])
        state = filt.belief
    else:
        p = filt.update(a, reading["observation"])
        state = filt.state
    return score(state, p, x, mask)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(args):
    import torch
    from research.smc import DEVICE
    torch.set_num_threads(2)
    x, mask = material(args)
    schedule_ids = schedule(args)
    filt = None if args.capture_only else controller(args.model, args.seed, args.object_id)
    readout = Readout()
    if args.model in EARLY:
        noise = dict(early_seed=(args.seed, args.object_id))
    else:
        noise = dict(bank=readout.noise_bank(args.seed, args.object_id))
    out = args.out
    info = dict(vars(args), out=out.name, inference_device=DEVICE, versions={
        name: installed(name) for name in ("newton", "isaaclab", "warp-lang", "torch", "numpy", "scipy")})
    out.mkdir(parents=True, exist_ok=False)
    write(out / "settings.json", info)
    np.savez_compressed(out / "truth.npz", x=x, mask=mask)
    rows = []
    with NewtonLab(support=args.support, device=args.device) as lab:
        camera = DenseCamera(lab.surface)
        np.savez_compressed(out / "surface.npz", vertices=lab.surface.vertices,
                            faces=lab.surface.faces, fixed=lab.fixed, radius=lab.surface.probe_radius)
        for j in range(args.presses):
            a = int(filt.choose() if schedule_ids is None else schedule_ids[j])
            print(f"Press {j+1}/{args.presses}, action {a:03d}", flush=True)
            raw, pose = lab.contact(x, a)
            record = camera.measure(raw, pose)
            diagnostics = {k: float(v) for k, v in raw.items() if np.ndim(v) == 0}
            row = dict(press=j + 1, action=a, **diagnostics,
                       visible_fraction=readout.visibility(a, record))
            if args.compact:
                raw = {k: v for k, v in raw.items() if k not in
                       ("vertices", "probe", "force", "time_s", "applied_force",
                        "location", "contact_valid")}
            path = out / f"press_{j+1:02d}.npz"
            if row["visible_fraction"] < .85:
                np.savez_compressed(path, action=a, **raw, **record)
                row.update(status="insufficient visibility")
                write(out / "partial.json", rows + [row])
                raise RuntimeError(f"Action {a} retained fewer than 85% of nominal tracks. See {path}.")
            reading = readout.encode(a, record, **noise)
            np.savez_compressed(path, action=a, **raw, **record, **reading)
            if filt is not None:
                stats, posterior = update(args.model, filt, reading, a, x, mask)
                np.savez_compressed(out / f"posterior_{j+1:02d}.npz", **posterior)
                row.update(stats)
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("action", "visible_fraction", "hold_normal_force_n",
                                                   "ap", "coverage90") if k in row}), flush=True)
    write(out / "summary.json", rows)
    print(f"Completed {len(rows)} fresh contacts. Results in {out}.")
    return rows
