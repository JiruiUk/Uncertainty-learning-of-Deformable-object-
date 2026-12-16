"""Simulate independent physical contacts and return their complete recordings."""

import numpy as np

from ..material import tet_cells, young_pa
from .diagnostics import summarize
from .geometry import PROBE_RADIUS, SUPPORTS, exterior, fixed_nodes, make_mesh
from .program import DT, SOURCE_HZ, TICKS_PER_FRAME, load_actions, mapped_pose
from .scene import Scene


WINDOW = 16
CONSECUTIVE = 3
SETTLE_MAX_S = 8.0


class NewtonLab:
    """A gel, its supports and a force-driven probe in one Newton scene.

    Use one context at a time. Every contact hard-resets the scene. The
    caller owns the camera, observation noise, posterior and action policy.
    """

    def __init__(self, support="bonded", device="cuda:0"):
        self.support = support
        self.rest, self.tets = make_mesh()
        self._ids, self.surface = exterior(self.rest, self.tets)
        anchors = fixed_nodes(self.rest, support)
        self.fixed = anchors[self._ids]
        self.cells = tet_cells(self.rest, self.tets)
        self.actions = load_actions()
        self.settings = SUPPORTS[support]
        self.scene = Scene(
            self.rest, self.tets, anchors, device, self.settings.gravity,
            self.settings.friction, self.settings.compensate,
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.scene.close()

    def _min_det(self, positions):
        reference = self.rest[self.tets]
        settled = positions[self.tets]
        ratio = (np.linalg.det(settled[:, 1:] - settled[:, :1])
                 / np.linalg.det(reference[:, 1:] - reference[:, :1]))
        if not np.isfinite(ratio).all() or (ratio <= 0).any():
            raise RuntimeError("Invalid or inverted tetrahedra after settling.")
        return float(ratio.min())

    def _equilibrate(self):
        """Require three stable 16-tick windows and a positive local Jacobian."""
        scene = self.scene
        hover = np.array([0.0, 0.0, 0.105])
        scene.place_probe(hover)
        pos, vel = scene.particles(), scene.velocities()
        consecutive = 0
        for tick in range(WINDOW, round(SETTLE_MAX_S / DT) + 1, WINDOW):
            for _ in range(WINDOW):
                scene.step(600*(hover - scene.position) - 7*scene.velocity)
            q, v = scene.particles(), scene.velocities()
            speed = np.sqrt(np.square(v).sum(axis=1).mean()) * 1000
            change = np.linalg.norm(q - pos, axis=1).max() * 1000
            net = scene.weight + scene.mass @ (v[:, 2] - vel[:, 2]) / (WINDOW*DT)
            if not np.isfinite([speed, change, net]).all():
                raise RuntimeError("Nonfinite state during gravity settling.")
            if scene.contact_count() or np.linalg.norm(hover - scene.position) > 0.001:
                raise RuntimeError("Probe interference during gravity settling.")
            stable = speed <= 0.5 and change <= 0.05 and abs(net - scene.weight) <= 0.01*scene.weight
            consecutive = consecutive + 1 if stable else 0
            pos, vel = q, v
            if consecutive == CONSECUTIVE:
                return q, (tick * DT, float(speed), float(change), float(net))
        raise RuntimeError(f"Gel failed to equilibrate within {SETTLE_MAX_S:g} s.")

    def _initialize(self, pose):
        scene = self.scene
        contacts = 0
        diagnostics = {}
        if self.support == "bonded":
            q, last = self._equilibrate()
            seconds, speed, change, net = last
            reference = q[self._ids]
            pose = mapped_pose(pose, self.surface, reference)
            scene.place_probe(pose.hover(), rebaseline=True)
            diagnostics.update(
                settle_last=np.array(last), settle_change_mm=change,
                settle_reaction_n=net, weight_n=float(scene.weight),
            )
        else:
            # Historical boundary probes start at their nominal hover and
            # use an undeformed image baseline even after the fixed dwell.
            reference = self.surface.vertices
            target = pose.hover()
            scene.place_probe(target)
            seconds, speed = 0.0, 0.0
            if self.settings.dwell:
                seconds = 0.75
                for _ in range(round(seconds / DT)):
                    force = (pose.servo_stiffness_n_m*(target - scene.position)
                             - pose.servo_damping_n_s_m*scene.velocity)
                    scene.step(force)
                speed = float(np.sqrt(np.square(scene.velocities()).sum(axis=1).mean())*1000)
                if scene.ground is not None:
                    contacts = scene.contact_count()
                    if contacts <= 0:
                        raise RuntimeError("No gel/ground contacts after settling.")
            if np.linalg.norm(target - scene.position) >= 0.001:
                raise RuntimeError("Probe drifted during the initial dwell.")
            q = scene.particles()

        gap = float(np.linalg.norm(q[self._ids] - pose.hover(), axis=1).min() - PROBE_RADIUS)
        if self.support == "bonded" and gap < 0.002:
            raise RuntimeError(f"Insufficient probe hover gap: {gap:g} m.")
        diagnostics.update(
            reference=reference, settle_s=seconds, settled_speed_mm_s=speed,
            settle_min_det=self._min_det(q), ground_contacts=contacts,
            effective_mu=scene.effective_mu, clear_hover_gap_m=gap,
            contact_point_m=np.asarray(pose.point), contact_normal=np.asarray(pose.normal),
            direction=np.asarray(pose.loading_direction), nominal_depth_m=pose.depth_m,
        )
        return pose, diagnostics

    def _execute(self, pose):
        """Measure the reaction from the probe's impulse balance over each frame."""
        scene = self.scene
        count = round(pose.duration * SOURCE_HZ) + 1
        vertices, probe, force = [], [], []
        applied = []
        impulse_rate = np.zeros(3)
        ticks = (count - 1) * TICKS_PER_FRAME
        for tick in range(ticks + 1):
            if tick % TICKS_PER_FRAME == 0:
                vertices.append(scene.particles()[self._ids].copy())
                probe.append(scene.position.copy())
                force.append(impulse_rate / TICKS_PER_FRAME)
                impulse_rate[:] = 0
            if tick == ticks:
                break
            command = pose.control(tick*DT, scene.position, scene.velocity)
            before = scene.velocity.copy()
            scene.step(command)
            impulse_rate += scene.probe_mass*(scene.velocity - before)/DT - command
            applied.append(command)
        raw = dict(
            vertices=np.array(vertices), probe=np.array(probe), force=np.array(force),
            time_s=np.arange(count)/SOURCE_HZ, applied_force=np.array(applied),
        )
        if not all(np.isfinite(x).all() for x in raw.values()):
            raise RuntimeError(f"Nonfinite trajectory during {pose.key}.")
        if np.linalg.norm(raw["probe"] - pose.hover(), axis=1).max() > 0.15:
            raise RuntimeError("Unphysical probe excursion.")
        raw["location"] = raw["probe"] - PROBE_RADIUS*np.asarray(pose.normal)
        raw["contact_valid"] = raw["force"] @ np.asarray(pose.normal) > 0.01
        return raw

    def contact(self, loge, action_id):
        """Return (recording, pose) for a 216-cell log(E/10000 Pa) material."""
        if (not isinstance(action_id, (int, np.integer)) or isinstance(action_id, bool)
                or not 0 <= action_id < len(self.actions)):
            raise ValueError("Expected a zero-based action index in [0, 149].")
        if self.scene.sim is None:
            raise RuntimeError("The Newton scene is closed.")
        self.scene.reset_material(young_pa(loge, self.cells))
        pose, diagnostics = self._initialize(self.actions[action_id])
        raw = self._execute(pose)
        raw.update(diagnostics)
        raw.update(summarize(raw, pose, self.surface, self.fixed))
        return raw, pose
