"""Generate hidden gel fields and transfer them to the Newton rest mesh.

The simulator receives x = log(E / 10 kPa). The binary inclusion mask is
ground truth for evaluation only. Neither array is an input to the policy.
"""
import json
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from research.fem import interpolation, lattice

MODES = ("prior", "null", "single", "multiple", "uniform", "0423")
WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
GRID = (6, 6, 6)
CELLS = 216


def tet_cells(rest, tets):
    """Map each tetrahedron's rest centroid to its voxel in x, y, z order."""
    rest = np.asarray(rest)
    low, high = rest.min(axis=0), rest.max(axis=0)
    if not np.isfinite(rest).all() or (high <= low).any():
        raise ValueError("Expected finite rest vertices spanning a volume.")
    centers = rest[tets].mean(axis=1)
    ijk = ((centers - low) / (high - low) * 6).astype(int).clip(0, 5)
    return np.ravel_multi_index(ijk.T, GRID)


def young_pa(x, cells):
    """Return Young's modulus in Pa at each tetrahedron without tail clipping."""
    x = np.asarray(x, dtype=np.float64)
    cells = np.asarray(cells)
    if x.shape != (CELLS,) or not np.isfinite(x).all():
        raise ValueError("Expected 216 finite log stiffnesses.")
    if cells.dtype.kind not in "iu" or ((cells < 0) | (cells >= CELLS)).any():
        raise ValueError("Cell indices must be integers in [0, 215].")
    with np.errstate(over="ignore", under="ignore"):
        values = 1e4 * np.exp(x[cells])
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Each modulus must be finite and positive.")
    return values


@lru_cache(maxsize=1)
def _prior():
    """Rebuild the original 7^3 nodal covariance and 8-point cell averages."""
    shape = (7, 7, 7)
    nodes = lattice(shape)
    gradient = nodes * 2 - 1
    distance = np.square(nodes[:, None] - nodes[None]).sum(-1)
    common = .4**2 * np.ones((343, 343)) + .18**2 * (gradient @ gradient.T)
    low = np.array([-.03, -.03, 0.])
    high = np.array([.03, .03, .06])
    centers = low + (high - low) * (lattice(GRID) * 5 / 6 + 1 / 12)
    offsets = np.array(list(product((-.25, .25), repeat=3)))
    points = centers[:, None] + offsets[None] * (high - low) / 6
    basis = interpolation(points.reshape(-1, 3), low, high, shape)
    average = basis.reshape(CELLS, 8, -1).mean(1)
    covariances = []
    for amplitude, length in ((.10, .3), (.30, .3), (.60, .18)):
        spatial = amplitude**2 * np.exp(-distance / (2 * length**2))
        nodal = common + spatial + .035**2 * np.eye(343)
        covariances.append(average @ nodal @ average.T)
    roots = np.linalg.cholesky(np.stack(covariances))
    # Reuse the precomputed sparse Gaussian factor and mixture probabilities.
    with np.load(WEIGHTS / "gravity.npz", allow_pickle=False) as w:
        jp, null_probability, sparse_factor = w["jp"], w["hp"][0], w["root"]
    design = json.loads((WEIGHTS / "prior.json").read_text(encoding="utf-8-sig"))
    return roots, jp, null_probability, sparse_factor, design


def _background(rng, count):
    roots, jp, *_ = _prior()
    component = rng.choice(3, count, p=jp)
    noise = rng.standard_normal((count, CELLS, 1))
    # Avoid materializing a separate 216 x 216 matrix for every object.
    fields = np.empty((count, CELLS))
    for j, root in enumerate(roots):
        take = component == j
        fields[take] = (root @ noise[take])[:, :, 0]
    return fields


def _inclusions(rng, count):
    # The float32 Gaussian draws and contrast order match research.smc.sparse_batch.
    *_, factor, design = _prior()
    latent = rng.standard_normal((count, CELLS), dtype=np.float32) @ factor
    contrast = rng.uniform(*design["log_contrast_bounds"], size=(count, 1)).astype("f4")
    mask = latent > design["cutoff"]
    return mask * contrast, mask


def blind_panel(count=768, stream=1371):
    """Generate the December 15 blind cohort, or a new prior panel on another stream.

    The total count is part of the random generator protocol. Use the original
    size and slice the returned arrays to reproduce a subset of this study.
    """
    if count < 1:
        raise ValueError("Expected at least one object.")
    rng = np.random.default_rng([13310101, 2, stream])
    x = _background(rng, count)
    delta, mask = _inclusions(rng, count)
    active = rng.random(count) >= _prior()[2]
    return x + active[:, None] * delta, mask & active[:, None]


def gravity_panel(count, positives, seed, *, candidates=None):
    """Generate stratified gravity cases, positive objects first.

    Stage A used twice the positive count as the mask candidate pool.
    Pass candidates=3*count for the corresponding Stage B protocol.
    """
    if count < 1 or not 0 <= positives <= count:
        raise ValueError("Expected a positive count and 0 <= positives <= count.")
    rng = np.random.default_rng(seed)
    x = _background(rng, count)
    mask = np.zeros_like(x, dtype=bool)
    if positives:
        pool = 2 * positives if candidates is None else candidates
        delta, regions = _inclusions(rng, pool)
        take = np.flatnonzero(regions.any(1))[:positives]
        if len(take) < positives:
            raise ValueError("Too few nonempty masks in the requested candidate pool.")
        x[:positives] += delta[take]
        mask[:positives] = regions[take]
    return x, mask


def make_material(mode="prior", seed=0):
    """Return (log stiffness, inclusion mask) for one object.

    'prior' is an unconditioned draw. The null, single and multiple controls
    share a seeded heterogeneous background. Single and multiple select one
    or at least two face-connected components in the thresholded random field.
    'uniform' gives constant 10 kPa. '0423' regenerates the reference cohort
    member. The last two modes ignore seed.
    """
    if mode not in MODES:
        raise ValueError(f"Choose a material from {MODES}.")
    if mode == "0423":
        x, mask = blind_panel()
        return x[423].copy(), mask[423].copy()
    empty = np.zeros(CELLS, dtype=bool)
    if mode == "uniform":
        return np.zeros(CELLS), empty
    rng = np.random.default_rng(seed)
    x = _background(rng, 1)[0]
    if mode == "null":
        return x, empty
    if mode == "prior":
        delta, mask = _inclusions(rng, 1)
        if rng.random() < _prior()[2]:
            return x, empty
        return x + delta[0], mask[0]
    for _ in range(32):
        delta, mask = _inclusions(rng, 64)
        for offset, region in zip(delta, mask):
            components = label(region.reshape(GRID))[1]
            if (mode == "single" and components == 1) or (mode == "multiple" and components >= 2):
                return x + offset, region.copy()
    raise RuntimeError(f"No {mode} example in 2048 draws. Try another seed.")
