"""Measurements of contact and support motion in physical units."""

import numpy as np

from .program import SOURCE_HZ


def _peak_rms(values):
    if not values.shape[1]:
        return 0.0
    squared = np.square(values).sum(axis=2)
    return float(np.sqrt(squared.mean(axis=1)).max())


def summarize(raw, pose, surface, fixed):
    """Evaluate held force and substrate motion relative to the first frame."""
    vertices = raw["vertices"].astype(float)
    delta = (vertices - vertices[0]) * 1000
    bottom = surface.fixture
    free = bottom & ~fixed
    tri = surface.vertices[surface.faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    pinned = fixed[surface.faces].all(axis=1)
    floor = bottom[surface.faces].all(axis=1)
    lifted = (delta[:, :, 2] > 1.0) & (vertices[:, :, 2] > 0.001) & free
    lift_area = lifted[:, surface.faces[floor]].mean(axis=2) @ area[floor] / area[floor].sum()
    anchor_motion = (vertices[:, fixed] - surface.vertices[fixed]) * 1000
    center = vertices.mean(axis=1)
    centered = vertices - center[:, None]
    u, _, vh = np.linalg.svd(centered[0].T @ centered)
    u[:, :, -1] *= np.sign(np.linalg.det(u @ vh))[:, None]
    cosine = (np.trace(u @ vh, axis1=1, axis2=2) - 1) / 2
    angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    time = raw["time_s"]
    begin = pose.prepare_s + pose.ramp_s
    hold = (time >= begin + 1 / SOURCE_HZ - 1e-9) & (time <= begin + pose.hold_s + 1e-9)
    if hold.sum() != 4:
        raise RuntimeError("Expected four hold frames per contact.")
    force = raw["force"][hold] @ np.asarray(pose.normal)
    return dict(
        hold_normal_force_n=float(force.mean()),
        valid_hold=int((force > 0.01).sum()),
        anchors=int(fixed.sum()),
        fixed_fraction=float(area[pinned].sum() / area[floor].sum()),
        anchor_drift_mm=float(np.linalg.norm(anchor_motion, axis=2).max()) if fixed.any() else 0.0,
        max_slip_mm=_peak_rms(delta[:, bottom, :2]),
        max_free_slip_mm=_peak_rms(delta[:, free, :2]),
        max_lift_mm=float(max(0.0, delta[:, free, 2].max())) if free.any() else 0.0,
        max_lift_fraction=float(lift_area.max()),
        max_translation_xy_mm=float(np.linalg.norm(center[:, :2] - center[0, :2], axis=1).max()*1000),
        max_rotation_deg=float(angle.max()),
    )
