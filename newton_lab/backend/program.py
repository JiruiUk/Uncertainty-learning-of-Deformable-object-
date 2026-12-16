"""Directional force controller and transport of press poses to a settled mesh."""

from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np

from .geometry import PROBE_RADIUS

SOURCE_HZ = 24
TICKS_PER_FRAME = 8
DT = 1.0 / (SOURCE_HZ * TICKS_PER_FRAME)


def _smooth(t):
    x = np.clip(t, 0.0, 1.0)
    return x**2 * (3 - 2*x)


@dataclass(frozen=True)
class SequencePress:
    """Entry in the 150-action bank. Time is in seconds and length in metres."""

    key: str
    point: tuple
    normal: tuple
    bounds_low: tuple
    bounds_high: tuple
    peak_n: float
    ramp_s: float
    hold_s: float
    unload_s: float
    lift_s: float
    travel_s: float
    approach_s: float
    wait_s: float
    depth_m: float
    force_limit_n: float
    servo_stiffness_n_m: float
    servo_damping_n_s_m: float
    clearance_m: float
    loading_direction: tuple

    def __post_init__(self):
        parameters = np.array([
            self.ramp_s, self.hold_s, self.unload_s, self.lift_s, self.travel_s,
            self.approach_s, self.wait_s, self.depth_m, self.force_limit_n,
            self.servo_stiffness_n_m, self.servo_damping_n_s_m, self.clearance_m,
        ])
        if not np.isfinite(parameters).all() or (parameters <= 0).any():
            raise ValueError("Expected finite, positive press parameters.")
        if self.depth_m > 0.012 or self.force_limit_n > 1.2:
            raise ValueError("Press exceeds the controller limits.")
        if (not np.isclose(np.linalg.norm(self.normal), 1)
                or not np.isclose(np.linalg.norm(self.loading_direction), 1)
                or np.dot(self.normal, self.loading_direction) <= 0.9):
            raise ValueError("Invalid press normal or loading direction.")

    @property
    def prepare_s(self):
        return self.lift_s + self.travel_s + self.approach_s

    @property
    def duration(self):
        end = self.prepare_s + self.ramp_s + self.hold_s + self.unload_s + self.wait_s
        return float(np.ceil(SOURCE_HZ * end) / SOURCE_HZ)

    def hover(self, radius=PROBE_RADIUS):
        return (np.asarray(self.point) + radius*np.asarray(self.normal)
                + self.clearance_m*np.asarray(self.loading_direction))

    def target_depth(self, time):
        age = time - self.prepare_s
        span = self.depth_m + self.clearance_m
        if age < 0:
            return -self.clearance_m
        if age < self.ramp_s:
            return float(-self.clearance_m + span*_smooth(age / self.ramp_s))
        if age < self.ramp_s + self.hold_s:
            return self.depth_m
        if age < self.ramp_s + self.hold_s + self.unload_s:
            u = (age - self.ramp_s - self.hold_s) / self.unload_s
            return float(self.depth_m - span*_smooth(u))
        return -self.clearance_m

    def control(self, time, probe, velocity):
        """Command the free, finite-mass probe with bounded PD feedback."""
        if time < self.prepare_s:
            hover = self.hover()
            high = max(self.bounds_high[2] + PROBE_RADIUS + 0.012, hover[2])
            if time < self.lift_s:
                target = np.array([probe[0], probe[1], high])
            elif time < self.lift_s + self.travel_s:
                target = np.array([hover[0], hover[1], high])
            else:
                target = hover
            force = np.clip(90*(target - probe) - 2.7*velocity, -1.2, 1.2)
        else:
            target = (np.asarray(self.point) + PROBE_RADIUS*np.asarray(self.normal)
                      - self.target_depth(time)*np.asarray(self.loading_direction))
            force = self.servo_stiffness_n_m*(target - probe) - self.servo_damping_n_s_m*velocity
        return force*min(1.0, self.force_limit_n / max(float(np.linalg.norm(force)), 1e-30))


def load_actions():
    path = Path(__file__).resolve().parents[2] / "weights" / "actions.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    if [item["index"] for item in rows] != list(range(150)):
        raise ValueError("Expected actions 0 through 149 in catalogue order.")
    return tuple(SequencePress(**item["pose"]) for item in rows)


def mapped_pose(pose, surface, settled):
    """Follow the material point and a local area-weighted exterior normal."""
    triangles = surface.vertices[surface.faces]
    point, vector = np.asarray(pose.point), np.asarray(pose.normal)
    planar = np.isclose((triangles - point) @ vector, 0, atol=1e-8).all(axis=1)
    faces = np.flatnonzero(planar)
    coord = np.flatnonzero(vector == 0)
    tri = triangles[faces][:, :, coord]
    weights = np.linalg.solve(
        (tri[:, 1:] - tri[:, :1]).transpose(0, 2, 1),
        (point[coord] - tri[:, 0])[..., None],
    )[..., 0]
    weights = np.column_stack((1 - weights.sum(1), weights))
    exact = np.flatnonzero((weights >= -1e-9).all(axis=1))[0]
    face = surface.faces[faces[exact]]
    nearby = faces[np.linalg.norm(triangles[faces].mean(1) - point, axis=1) <= 0.005]
    ids = surface.faces[nearby if len(nearby) else faces[exact:exact+1]]

    def normals(q):
        return np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])

    signs = np.sign(normals(surface.vertices[ids]) @ vector)
    normal = signs @ normals(settled[ids])
    length = np.linalg.norm(normal)
    if not length or not np.isfinite(length) or not signs.all():
        raise RuntimeError("Degenerate contact patch on the settled surface.")
    normal /= length
    # Rodrigues' shortest rotation carries the original oblique loading direction.
    axis = np.cross(vector, normal)
    cosine = vector @ normal
    if cosine <= 0.5:
        raise RuntimeError("Excessive rotation of the settled contact patch.")
    d = np.asarray(pose.loading_direction)
    rotated = d + np.cross(axis, d) + np.cross(axis, np.cross(axis, d))/(1 + cosine)
    return replace(
        pose, point=tuple(weights[exact] @ settled[face]), normal=tuple(normal),
        loading_direction=tuple(rotated), bounds_low=tuple(settled.min(axis=0)),
        bounds_high=tuple(settled.max(axis=0)),
    )
