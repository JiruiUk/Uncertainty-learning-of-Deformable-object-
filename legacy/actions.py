"""Five-face press geometry, contact observable and elastic response kernels."""
import hashlib
import json
from dataclasses import dataclass, asdict
from itertools import product, permutations
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

LOW = np.array([-.03, -.03, 0.])
HIGH = np.array([.03, .03, .06])

@dataclass(frozen=True)
class SurfacePose:
    key: str
    point: tuple
    normal: tuple
    bounds_low: tuple
    bounds_high: tuple
    peak_n: float
    ramp_s: float
    hold_s: float
    unload_s: float
    lift_s: float = 0.35
    travel_s: float = 0.4
    approach_s: float = 0.45
    wait_s: float = 0.65

    def __post_init__(self):
        values = np.r_[self.point, self.normal, self.bounds_low, self.bounds_high, self.peak_n, self.ramp_s, self.hold_s, self.unload_s, self.lift_s, self.travel_s, self.approach_s, self.wait_s]
        if not self.key or not np.isfinite(values).all() or (not np.isclose(np.linalg.norm(self.normal), 1.0)) or (not 0 < self.peak_n <= 1.2) or (min(self.ramp_s, self.hold_s, self.unload_s, self.lift_s, self.travel_s, self.approach_s, self.wait_s) <= 0):
            raise ValueError('Invalid directional press')

    @property
    def prepare_s(self):
        return self.lift_s + self.travel_s + self.approach_s

    @property
    def duration(self):
        return float(np.ceil(24 * (self.prepare_s + self.ramp_s + self.hold_s + self.unload_s + self.wait_s)) / 24)

    def hover(self, radius):
        return np.asarray(self.point) + (radius + 0.0058) * np.asarray(self.normal)

    def route(self, start, radius):
        hover = self.hover(radius)
        high = max(self.bounds_high[2] + radius + 0.012, start[2], hover[2])
        return np.array([start, [start[0], start[1], high], [hover[0], hover[1], high], hover])

    def control(self, time, probe, velocity, top, radius):
        (p, v, n) = (np.asarray(probe), np.asarray(velocity), np.asarray(self.normal))
        hover = self.hover(radius)
        high = max(self.bounds_high[2] + radius + 0.012, hover[2])
        if time < self.lift_s:
            target = np.array([p[0], p[1], high])
        elif time < self.lift_s + self.travel_s:
            target = np.array([hover[0], hover[1], high])
        else:
            target = hover
        force = 90 * (target - p) - 2.7 * v
        age = time - self.prepare_s
        if 0 <= age < self.ramp_s + self.hold_s + self.unload_s:
            rise = np.clip(age / self.ramp_s, 0.0, 1.0)
            fall = np.clip((age - self.ramp_s - self.hold_s) / self.unload_s, 0.0, 1.0)
            envelope = rise * rise * (3 - 2 * rise) - fall * fall * (3 - 2 * fall)
            tangent_error = np.asarray(self.point) - p
            tangent_error -= tangent_error @ n * n
            tangent_velocity = v - v @ n * n
            force = 90 * tangent_error - 2.7 * tangent_velocity - (self.peak_n * envelope + 0.8 * (v @ n)) * n
        return np.clip(force, -1.2, 1.2)

@dataclass(frozen=True)
class DepthPose(SurfacePose):
    depth_m: float = 0.004
    force_limit_n: float = 1.2
    servo_stiffness_n_m: float = 600.0
    servo_damping_n_s_m: float = 7.0
    clearance_m: float = 0.0058

    def __post_init__(self):
        super().__post_init__()
        values = np.array([self.depth_m, self.force_limit_n, self.servo_stiffness_n_m, self.servo_damping_n_s_m, self.clearance_m])
        if not np.isfinite(values).all() or (values <= 0).any() or self.force_limit_n > 1.2 or (self.depth_m > 0.012):
            raise ValueError('Invalid bounded depth program')

    def target_depth(self, time):
        age = time - self.prepare_s
        smooth = lambda t: np.clip(t, 0.0, 1.0) ** 2 * (3 - 2 * np.clip(t, 0.0, 1.0))
        if age < 0:
            return -self.clearance_m
        if age < self.ramp_s:
            return float(-self.clearance_m + (self.depth_m + self.clearance_m) * smooth(age / self.ramp_s))
        if age < self.ramp_s + self.hold_s:
            return self.depth_m
        if age < self.ramp_s + self.hold_s + self.unload_s:
            u = (age - self.ramp_s - self.hold_s) / self.unload_s
            return float(self.depth_m - (self.depth_m + self.clearance_m) * smooth(u))
        return -self.clearance_m

    def control(self, time, probe, velocity, top, radius):
        if time < self.prepare_s:
            force = super().control(time, probe, velocity, top, radius)
            return force * min(1.0, self.force_limit_n / max(float(np.linalg.norm(force)), 1e-30))
        target = np.asarray(self.point) + (radius - self.target_depth(time)) * np.asarray(self.normal)
        force = self.servo_stiffness_n_m * (target - probe) - self.servo_damping_n_s_m * np.asarray(velocity)
        return force * min(1.0, self.force_limit_n / max(float(np.linalg.norm(force)), 1e-30))

def lattice(shape):
    if len(shape) != 3 or any((int(n) != n or n < 1 for n in shape)):
        raise ValueError('Invalid property lattice')
    return np.array(list(product(*[np.linspace(0, 1, n) if n > 1 else [0.5] for n in shape])))

def interpolation(points, low, high, shape):
    """Trilinear basis in observed exterior coordinates (no hidden labels)."""
    lattice(shape)
    fraction = ((np.asarray(points) - low) / (np.asarray(high) - low)).clip(0, 1)
    result = np.ones((len(points), 1))
    for (axis, size) in enumerate(shape):
        if size == 1:
            weights = np.ones((len(points), 1))
        else:
            coordinate = fraction[:, axis] * (size - 1)
            weights = np.maximum(1 - np.abs(coordinate[:, None] - np.arange(size)), 0)
        result = (result[:, :, None] * weights[:, None]).reshape(len(points), -1)
    return result

@dataclass(frozen=True)
class SequencePress(DepthPose):
    loading_direction: tuple = (0.0, 0.0, 1.0)

    def __post_init__(self):
        super().__post_init__()
        if not np.isclose(np.linalg.norm(self.loading_direction), 1.0) or np.dot(self.normal, self.loading_direction) <= 0.9:
            raise ValueError('Invalid bounded loading direction')

    def hover(self, radius):
        return np.asarray(self.point) + radius * np.asarray(self.normal) + self.clearance_m * np.asarray(self.loading_direction)

    def control(self, time, probe, velocity, top, radius):
        if time < self.prepare_s:
            return super().control(time, probe, velocity, top, radius)
        target = np.asarray(self.point) + radius * np.asarray(self.normal) - self.target_depth(time) * np.asarray(self.loading_direction)
        force = self.servo_stiffness_n_m * (target - probe) - self.servo_damping_n_s_m * np.asarray(velocity)
        return force * min(1.0, self.force_limit_n / max(float(np.linalg.norm(force)), 1e-30))

def make_press(pose):
    return SequencePress(**pose)

def make_actions(low, high):
    (low, high) = (np.asarray(low), np.asarray(high))
    mid = (low + high) / 2
    actions = []
    for (face, n) in enumerate(((0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))):
        n = np.array(n, float)
        axis = int(np.argmax(abs(n)))
        center = mid.copy()
        center[axis] = high[axis] if n[axis] > 0 else low[axis]
        guide = np.eye(3)[int(np.argmin(abs(n)))]
        u = np.cross(n, guide)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        for (position, (a, b)) in enumerate(((0.0, 0.0), (-0.01, 0.0), (0.01, 0.0), (0.0, -0.01), (0.0, 0.01))):
            point = center + a * u + b * v
            for depth in (0.003, 0.005):
                for angle in (-15.0, 0.0, 15.0):
                    theta = np.deg2rad(angle)
                    d = np.cos(theta) * n + np.sin(theta) * u
                    p = dict(key='pending', point=point.tolist(), normal=n.tolist(), bounds_low=low.tolist(), bounds_high=high.tolist(), peak_n=0.7, ramp_s=3 / 24, hold_s=4 / 24, unload_s=3 / 24, lift_s=3 / 24, travel_s=4 / 24, approach_s=4 / 24, wait_s=8 / 24, depth_m=depth, force_limit_n=1.2, servo_stiffness_n_m=600.0, servo_damping_n_s_m=7.0, clearance_m=0.0058, loading_direction=d.tolist())
                    p['key'] = 'seq_' + hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:18]
                    actions.append(dict(index=len(actions), face=face, position=position, angle_deg=angle, tangent=[a, b], pose=asdict(make_press(p))))
    return actions

def design_features(actions):
    Z = []
    S = []
    for a in actions:
        face = np.eye(5)[a['face']]
        depth = (a['pose']['depth_m'] - 0.004) / 0.001
        angle = a['angle_deg'] / 15
        Z.append(np.r_[face, np.array(a['tangent']) / 0.01, depth, angle, angle * angle])
        S.append(np.r_[face, depth])
    return (np.array(Z), np.array(S))

def action_kernel(actions, length):
    p = np.array([a['pose']['point'] for a in actions])
    d = np.array([a['pose']['loading_direction'] for a in actions])
    depth = np.log([a['pose']['depth_m'] for a in actions])
    face = np.array([a['face'] for a in actions])
    distance = np.square(p[:, None] - p[None]).sum(-1) / length ** 2 + np.square(d[:, None] - d[None]).sum(-1) / 0.4 ** 2 + np.square(depth[:, None] - depth[None]) / 0.5 ** 2
    return 0.15 + 0.15 * (face[:, None] == face[None]) + 0.7 * np.exp(-distance / 2) + np.eye(len(actions)) * 1e-06

def mechanical_mesh(low, high, nodes):
    p = np.asarray(low) + (np.asarray(high) - low) * lattice((nodes,) * 3)
    tets = []
    for cell in product(range(nodes - 1), repeat=3):
        for order in permutations(range(3)):
            offsets = np.zeros((4, 3), int)
            offsets[1, order[0]] = 1
            offsets[2] = offsets[1]
            offsets[2, order[1]] = 1
            offsets[3] = 1
            grid = np.array(cell) + offsets
            tets.append(np.ravel_multi_index(grid.T, (nodes,) * 3))
    return (p, np.array(tets))

def energy_kernels(actions, low, high, nodes=7):
    (p, tets) = mechanical_mesh(low, high, nodes)
    nu = 0.43
    mu = 1 / (2 * (1 + nu))
    lam = nu / ((1 + nu) * (1 - 2 * nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    np.fill_diagonal(D[:3, :3], lam + 2 * mu)
    D[3:, 3:] = np.eye(3) * mu
    elements = []
    dofs = []
    rows = []
    cols = []
    values = []
    for tet in tets:
        X = p[tet]
        A = np.c_[np.ones(4), X]
        gradient = np.linalg.inv(A)[1:].T
        volume = abs(np.linalg.det(X[1:] - X[0])) / 6
        B = np.zeros((6, 12))
        for (i, (x, y, z)) in enumerate(gradient):
            j = 3 * i
            B[0, j] = x
            B[1, j + 1] = y
            B[2, j + 2] = z
            B[3, j] = y
            B[3, j + 1] = x
            B[4, j + 1] = z
            B[4, j + 2] = y
            B[5, j] = z
            B[5, j + 2] = x
        K = 10000.0 * volume * (B.T @ D @ B)
        ids = (tet[:, None] * 3 + np.arange(3)).ravel()
        elements.append(K)
        dofs.append(ids)
        rows.extend(np.repeat(ids, 12))
        cols.extend(np.tile(ids, 12))
        values.extend(K.ravel())
    nd = 3 * len(p)
    K = coo_matrix((values, (rows, cols)), shape=(nd, nd)).tocsc()
    free = np.repeat(~np.isclose(p[:, 2], low[2]), 3)
    solver = splu(K[free][:, free])
    elements = np.array(elements)
    dofs = np.array(dofs)
    center = p[tets].mean(1)
    ids = np.minimum(((center - low) / (np.asarray(high) - low) * 6).astype(int), 5)
    region = np.ravel_multi_index(ids.T, (6, 6, 6))
    smooth = interpolation(center, np.asarray(low) + (np.asarray(high) - low) / 12, np.asarray(high) - (np.asarray(high) - low) / 12, (6, 6, 6))
    results = []
    energies = []
    for action in actions:
        pose = action['pose']
        n = np.array(pose['normal'])
        d = np.array(pose['loading_direction'])
        point = np.array(pose['point']) - pose['depth_m'] * (d - d @ n * n)
        surface = np.isclose((p - np.array(pose['point'])) @ n, 0.0)
        delta = p - point
        tangent = delta - (delta @ n)[:, None] * n
        radius = np.sqrt(0.009 * pose['depth_m'])
        weight = np.exp(-np.square(tangent).sum(1) / (2 * radius ** 2)) * surface
        weight /= weight.sum()
        f = (-weight[:, None] * d).ravel()
        u = np.zeros(nd)
        u[free] = solver.solve(f[free])
        ue = u[dofs]
        e = np.einsum('ni,nij,nj->n', ue, elements, ue) / 2
        e = np.maximum(e, 0.0)
        energies.append(float(e.sum()))
        results.append(e / e.sum())
    W = np.array(results)
    cell = np.array([np.bincount(region, weights=w, minlength=216) for w in W])
    sm = W @ smooth
    return dict(cell=cell, smooth=sm, strain_energy=np.array(energies), mechanical_nodes=p, mechanical_tets=tets)

def apparent_modulus(row, pose, radius=0.009):
    """Log apparent Hertz modulus from measured reaction AND actual indentation.

    The bias likelihood accounts for deviations caused by finite geometry,
    contact, discretization and dynamics.
    """
    time = np.arange(len(row['probe'])) / 24
    n = np.array(pose.normal)
    depth = radius - (row['probe'] - pose.point) @ n
    force = row['force'] @ n
    hold = (time >= pose.prepare_s + pose.ramp_s + 1 / 24 - 1e-09) & (time <= pose.prepare_s + pose.ramp_s + pose.hold_s + 1e-09)
    valid = hold & (depth > 1e-05) & (force > 0.0001)
    if valid.sum() < 2:
        raise ValueError(f'Insufficient positive hold observations: {pose.key}, depths={depth[hold]}, forces={force[hold]}')
    values = np.log(force[valid]) - 1.5 * np.log(depth[valid]) - np.log(4 / 3 * np.sqrt(radius) / (1 - 0.43 ** 2))
    return dict(y=float(values.mean()), hold_frames=int(valid.sum()), within_hold_std=float(values.std()), actual_depth_m=float(depth[valid].mean()), normal_force_n=float(force[valid].mean()))
