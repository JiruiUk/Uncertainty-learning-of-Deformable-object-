"""Headless, force-driven Isaac Lab scene with Newton VBD soft contacts."""

import numpy as np

from .geometry import CUBE_SIZE, PARTICLE_RADIUS, PROBE_MASS, PROBE_RADIUS
from .program import DT


def _configuration(device, gravity):
    from isaaclab.sim import SimulationCfg
    from isaaclab_newton.physics import (
        NewtonCfg, NewtonCollisionPipelineCfg, NewtonSoftContactCfg, VBDSolverCfg,
    )

    return SimulationCfg(
        device=device,
        dt=DT,
        gravity=(0.0, 0.0, -gravity),
        create_stage_in_memory=True,
        save_logs_to_file=False,
        physics=NewtonCfg(
            num_substeps=2,
            collision_decimation=1,
            solver_cfg=VBDSolverCfg(iterations=20, rigid_body_particle_contact_buffer_size=1024),
            soft_contact_cfg=NewtonSoftContactCfg(
                soft_contact_ke=3e4, soft_contact_kd=1e-4, soft_contact_mu=0.4,
            ),
            collision_cfg=NewtonCollisionPipelineCfg(
                soft_contact_margin=0.002, enable_rigid_soft_full_surface_contact=True,
            ),
        ),
    )


def _populate(builder, rest, tets, fixed, friction):
    import warp as wp

    builder.begin_world(label="jelly_press")
    # The full material field replaces this initial registration value before
    # the first simulation tick of every experiment.
    e, nu = 8000.0, 0.43
    builder.add_soft_mesh(
        pos=(0, 0, 0), rot=wp.quat_identity(), scale=1.0, vel=(0, 0, 0),
        vertices=rest.tolist(), indices=tets.ravel(), density=1050.0,
        k_mu=e / (2 * (1 + nu)), k_lambda=e * nu / ((1 + nu) * (1 - 2 * nu)),
        k_damp=15.0, particle_radius=PARTICLE_RADIUS, label="Jelly",
    )
    for node in np.flatnonzero(fixed):
        builder.particle_mass[node] = 0.0

    start = (0, 0, CUBE_SIZE + PROBE_RADIUS + 0.0008)
    probe = builder.add_body(xform=wp.transform(start, wp.quat_identity()), label="SpatialProbe")
    sphere_density = PROBE_MASS / (4 / 3 * np.pi * PROBE_RADIUS**3)
    builder.add_shape_sphere(
        body=probe, radius=PROBE_RADIUS,
        cfg=builder.ShapeConfig(density=sphere_density, ke=3e4, kd=1e-4, mu=0.25),
    )
    if friction is not None:
        # Newton mixes friction as sqrt(gel_mu * ground_mu).
        builder.add_ground_plane(
            height=-PARTICLE_RADIUS,
            cfg=builder.ShapeConfig(
                density=0.0, ke=3e4, kd=1e-4, mu=friction**2 / 0.4,
                has_shape_collision=False, has_particle_collision=True,
            ),
            label="BoundaryPilotGround",
        )
    builder.end_world()
    return probe


class Scene:
    """Own a single Isaac Lab context and its Newton buffers."""

    def __init__(self, rest, tets, fixed, device, gravity, friction, compensate):
        import warp as wp
        from isaaclab.sim import SimulationContext
        from isaaclab_newton.physics import NewtonBuilderCfg

        self.wp = wp
        self.compensate = compensate
        self.fixed = fixed
        self.sim = SimulationContext(_configuration(device, gravity))
        try:
            self.manager = self.sim.physics_manager
            self.builder = self.sim.get_or_create_backend(
                NewtonBuilderCfg(physics_cfg=self.sim.cfg.physics)
            )
            self.probe = _populate(self.builder, rest, tets, fixed, friction)
            self._reset()
            model = self.manager.get_model()
            if model.tet_count != len(tets):
                raise RuntimeError("Newton did not load all gel tetrahedra.")
            self.mass = model.particle_mass.numpy().astype(float)
            self.weight = gravity * self.mass.sum()
            ground = np.flatnonzero(model.shape_body.numpy() < 0)
            if len(ground) != int(friction is not None):
                raise RuntimeError("Unexpected ground geometry.")
            self.ground = None if friction is None else int(ground[0])
            self.effective_mu = 0.0
            if self.ground is not None:
                self.effective_mu = float(np.sqrt(
                    float(model.soft_contact_mu)*float(model.shape_material_mu.numpy()[self.ground])
                ))
                if abs(self.effective_mu - friction) > 1e-6:
                    raise RuntimeError("Effective ground friction differs from the request.")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.sim is not None:
            self.sim.clear_instance()
            self.sim = None

    def _reset(self):
        self.sim.reset()
        model = self.manager.get_model()
        model.set_gravity(self.sim.cfg.gravity)
        self.probe_mass = float(model.body_mass.numpy()[self.probe])
        self._read_probe()

    def reset_material(self, young):
        """Reset all states and assign per-tet Lame coefficients and damping."""
        self._reset()
        model = self.manager.get_model()
        if not np.array_equal(model.particle_inv_mass.numpy() == 0, self.fixed):
            raise RuntimeError("The physical anchor mask changed during reset.")
        material = model.tet_materials.numpy()
        material[:, 0] = young / (2 * 1.43)
        material[:, 1] = young * 0.43 / (1.43 * 0.14)
        material[:, 2] = 15.0
        if not np.isfinite(material).all() or (material <= 0).any():
            raise ValueError("Invalid material parameters in the Newton buffer.")
        model.tet_materials.assign(material)

    @property
    def state(self):
        return self.manager.get_state_0()

    def particles(self):
        return self.state.particle_q.numpy()

    def velocities(self):
        return self.state.particle_qd.numpy()

    def contact_count(self):
        contacts = self.manager.get_contacts()
        n = int(contacts.soft_contact_count.numpy()[0])
        if self.ground is None:
            return n
        return int(np.sum(contacts.soft_contact_shape.numpy()[:n] == self.ground))

    def _read_probe(self):
        self.position = self.state.body_q.numpy()[self.probe, :3]
        self.velocity = self.state.body_qd.numpy()[self.probe, :3]

    def place_probe(self, target, rebaseline=False):
        state = self.state
        transform = state.body_q.numpy()
        transform[self.probe, :3] = target
        state.body_q.assign(transform)
        self._read_probe()
        if rebaseline:
            # A discontinuous transfer after settling would otherwise create
            # a spurious rigid-body history transient in Newton VBD.
            state.body_qd.zero_()
            self.manager._solver.reset(state, flags=0)
            self.manager._collision_pipeline.reset_contact_matching()

    def step(self, force):
        if self.compensate:
            force = np.asarray(force) + [0, 0, self.probe_mass * 9.81]
        wrench = self.wp.spatial_vector(float(force[0]), float(force[1]), float(force[2]), 0, 0, 0)
        self.state.body_f[self.probe:self.probe + 1].fill_(wrench)
        self.sim.step(render=False)
        self._read_probe()
