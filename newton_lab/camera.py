"""Two calibrated cameras, hold-window track selection and 16-channel readout."""
from pathlib import Path

import numpy as np

from research.fem import Operators, cameras, project, visible_grid


WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


class DenseCamera:
    """Track 720 material markers on exterior triangles of a 60 mm cube."""

    def __init__(self, surface):
        rest = surface.vertices
        self.points, normals = visible_grid(rest.min(0), rest.max(0))
        self.projection, self.eyes = cameras()
        self.radius = surface.probe_radius
        mesh = rest[surface.faces]
        stencil, weights, orientation = [], [], []
        for point, normal in zip(self.points, normals):
            plane = np.isclose((mesh - point) @ normal, 0, atol=1e-8).all(1)
            axes = np.flatnonzero(normal == 0)
            tri = mesh[plane][:, :, axes]
            basis = (tri[:, 1:] - tri[:, :1]).transpose(0, 2, 1)
            w = np.linalg.solve(basis, (point[axes] - tri[:, 0])[..., None])[..., 0]
            w = np.column_stack((1 - w.sum(1), w))
            candidates = np.flatnonzero((w >= -1e-8).all(1) & (w <= 1 + 1e-8).all(1))
            if not len(candidates):
                raise ValueError("Surface triangle coverage is incomplete.")
            k = candidates[0]
            face = surface.faces[np.flatnonzero(plane)[k]]
            a, b, c = rest[face]
            orientation.append(np.sign(np.cross(b - a, c - a) @ normal))
            stencil.append(face)
            weights.append(w[k])
        self.faces = np.array(stencil)
        self.weights = np.array(weights)
        self.orient = np.array(orientation)
        np.testing.assert_allclose(self.points, self.markers(rest), atol=1e-10)

    def markers(self, surface):
        return np.einsum("nq,nqi->ni", self.weights, surface[self.faces])

    def measure(self, raw, pose):
        """Average the four physical hold samples against the pre-press reference."""
        t = np.asarray(raw["time_s"])
        start = pose.prepare_s + pose.ramp_s
        hold = (t >= start + 1/24 - 1e-9) & (t <= start + pose.hold_s + 1e-9)
        if hold.sum() != 4:
            raise ValueError("Expected four hold samples at 24 Hz.")
        baseline = project(self.markers(raw["reference"]), self.projection)
        tri = raw["vertices"][hold][:, self.faces]
        xyz = np.einsum("nq,fnqi->fni", self.weights, tri)
        uv = project(xyz, self.projection)
        normal = np.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0])
        normal *= self.orient[None, :, None]
        ray = xyz[:, None] - self.eyes[None, :, None]
        front = np.einsum("fni,fcni->fcn", normal, -ray) > 0
        probe = raw["probe"][hold]
        tip = probe[:, None] - self.eyes[None]
        along = np.einsum("fci,fcni->fcn", tip, ray) / np.square(ray).sum(-1)
        d2 = np.square(along[..., None] * ray - tip[:, :, None]).sum(-1)
        blocked = (along > 0) & (along < 1) & (d2 < self.radius**2)
        valid = front & ~blocked & ((uv >= 1) & (uv < 319)).all(-1)
        displacement = (uv - baseline).mean(0)
        if not np.isfinite(displacement).all():
            raise FloatingPointError("Nonfinite camera displacement.")
        return dict(displacement=displacement.astype("f4"), visible=valid.all(0),
                    force_n=raw["force"][hold].astype("f4"), probe_m=probe.astype("f4"),
                    hold_time_s=t[hold])


class Readout:
    """Reuse the original QR signs, marker order and per-action sensor covariance."""

    def __init__(self, weights=WEIGHTS):
        with np.load(weights / "gravity.npz", allow_pickle=False) as z:
            self.R, self.points = z["R"], z["points"]
            self.rows = [dict(index=z[f"index_{a}"], basis=z[f"basis_{a}"]) for a in range(150)]
        self.chol = np.linalg.cholesky(self.R)

    def visibility(self, a, record):
        return float(record["visible"].ravel()[self.rows[a]["index"]].mean())

    def noise_bank(self, seed, object_id):
        # Common random numbers across planners. Order of action requests is immaterial.
        rng = np.random.default_rng([seed, 3, int(object_id)])
        return (self.chol @ rng.standard_normal((150, 16, 1)))[:, :, 0]

    def encode(self, a, record, *, bank=None, early_seed=None):
        """Return the clean signal, injected noise, noisy observation and mask diagnostics."""
        if (bank is None) == (early_seed is None):
            raise ValueError("Supply a fixed-depth noise bank or a mixed-depth seed.")
        row = self.rows[a]
        cam, node = divmod(row["index"], 720)
        dist = np.square(self.points[node, None] - self.points[None, node]).sum(2)
        R = .35**2 * (.8 * np.eye(len(node)) +
                      .2 * np.exp(-dist / (2 * .01**2)) * (cam[:, None] == cam))
        # Build one dense noise map at a time rather than caching all 150.
        ops = object.__new__(Operators)
        ops.out = {a: dict(**row, mean_noise=np.kron(np.linalg.cholesky(R), np.eye(2)))}
        clean, L, valid, _ = ops.observed(a, record)
        sensor = L @ L.T
        if bank is not None:
            noise = bank[a]
        else:
            seed, i = early_seed
            rng = np.random.default_rng([seed, 13, int(i), int(a)])
            noise = L @ rng.standard_normal(L.shape[1])
        if not np.isfinite(clean + noise).all() or not np.isfinite(sensor).all():
            raise FloatingPointError(f"Invalid readout for action {a}.")
        return dict(clean=clean, noise=noise, observation=clean + noise, sensor=sensor,
                    visible_fraction=valid.mean(),
                    relative_sensor_error=np.linalg.norm(sensor - self.R[a]) / np.linalg.norm(self.R[a]))
