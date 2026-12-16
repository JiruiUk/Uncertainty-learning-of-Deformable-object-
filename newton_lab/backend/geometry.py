"""Procedural Newton mesh, exterior topology and physical support masks in SI units."""

from dataclasses import dataclass
from itertools import permutations, product

import numpy as np


CUBE_SIZE = 0.060
PARTICLE_RADIUS = 0.00045
PROBE_RADIUS = 0.009
PROBE_MASS = 0.020

@dataclass(frozen=True)
class Support:
    """Friction is the effective gel/plane coefficient, or None for no plane."""

    gravity: float = 9.81
    friction: float | None = None
    dwell: bool = False
    compensate: bool = True


SUPPORTS = {
    "bonded": Support(),  # Direct equilibration with a remapped press pose.
    "zero_g": Support(gravity=0, compensate=False),
    "friction_02": Support(friction=0.2, dwell=True),
    "friction_05": Support(friction=0.5, dwell=True),
    "friction_10": Support(friction=1.0, dwell=True),
    "fixed_50": Support(friction=0.5, dwell=True),
    "fixed_25": Support(friction=0.5, dwell=True),
    "fixed_point": Support(friction=0.5, dwell=True),
    # Full-anchor diagnostics isolate the legacy preload and floor effects.
    "control_gravity": Support(),
    "control_plane": Support(gravity=0, friction=0.5, compensate=False),
    "control_settle": Support(gravity=0, dwell=True, compensate=False),
    "control_compensation": Support(gravity=0),
    "control_gravity_settle": Support(dwell=True),
    "control_all_on": Support(friction=0.5, dwell=True),
}


def make_mesh():
    """Return 2,197 rest nodes and 10,368 positive-volume tetrahedra.

    The original grid refines a central 13 mm cube. The region is meshed
    continuously, so any stiff inclusions are part of the elastic material.
    """
    half, inner = CUBE_SIZE / 2, 0.013 / 2
    axis = np.concatenate((
        np.linspace(-half, -inner, 4, endpoint=False),
        np.linspace(-inner, inner, 4, endpoint=False),
        np.linspace(inner, half, 5),
    ))
    points = np.stack(np.meshgrid(axis, axis, axis + half, indexing="ij"), axis=-1)
    cells = np.array(list(product(range(len(axis) - 1), repeat=3)))
    steps = np.eye(3, dtype=int)
    patterns = []
    for a, b, _ in permutations(range(3)):
        offsets = np.array([[0, 0, 0], steps[a], steps[a] + steps[b], [1, 1, 1]])
        if np.linalg.det(offsets[1:]) < 0:
            offsets[[1, 2]] = offsets[[2, 1]]
        patterns.append(offsets)
    grid = cells[:, None, None, :] + np.array(patterns)[None, ...]
    indices = np.ravel_multi_index(tuple(np.moveaxis(grid, -1, 0)), points.shape[:3])
    return points.reshape(-1, 3), indices.reshape(-1, 4)


@dataclass(frozen=True)
class Surface:
    """Nominal exterior used by the camera, independent of actual anchoring."""

    vertices: np.ndarray
    faces: np.ndarray
    fixture: np.ndarray
    probe_radius: float = PROBE_RADIUS
    probe_mass: float = PROBE_MASS


def exterior(rest, tets):
    """Return volume node indices and the corresponding outward surface."""
    triangles = tets[:, ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))].reshape(-1, 3)
    _, first, counts = np.unique(
        np.sort(triangles, axis=1), axis=0, return_index=True, return_counts=True
    )
    exposed = triangles[first[counts == 1]]
    ids, faces = np.unique(exposed, return_inverse=True)
    return ids, Surface(rest[ids], faces.reshape(-1, 3), np.isclose(rest[ids, 2], 0))


def fixed_nodes(rest, support):
    """Mark material nodes to pin by setting their Newton mass to zero."""
    if support not in SUPPORTS:
        raise ValueError(f"Unknown physical support: {support!r}")
    bottom = np.isclose(rest[:, 2], 0)
    if support.startswith("friction"):
        return np.zeros(len(rest), dtype=bool)
    if support in ("fixed_50", "fixed_25"):
        fixed = bottom & (rest[:, 0] >= -1e-10)
        return fixed if support == "fixed_50" else fixed & (rest[:, 1] >= -1e-10)
    if support == "fixed_point":
        fixed = np.zeros(len(rest), dtype=bool)
        fixed[np.argmin(np.linalg.norm(rest, axis=1))] = True
        if np.linalg.norm(rest[fixed]) >= 1e-10:
            raise ValueError("No central anchor node on the bottom face.")
        return fixed
    return bottom
