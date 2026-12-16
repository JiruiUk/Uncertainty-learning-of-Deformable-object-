"""Backend regression tests. Native GPU checks require NEWTON_LAB_GPU_TESTS=1."""

import os
from pathlib import Path
import unittest

import numpy as np

from . import (
    DT, SOURCE_HZ, SUPPORTS, NewtonLab, exterior, fixed_nodes,
    load_actions, make_mesh, mapped_pose,
)
from .diagnostics import summarize
from .geometry import PROBE_RADIUS


class MechanicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rest, cls.tets = make_mesh()
        cls.ids, cls.surface = exterior(cls.rest, cls.tets)
        cls.actions = load_actions()

    def test_mesh_volume_and_winding(self):
        self.assertEqual(self.rest.shape, (2197, 3))
        self.assertEqual(self.tets.shape, (10368, 4))
        tet = self.rest[self.tets]
        volume = np.linalg.det(tet[:, 1:] - tet[:, :1]) / 6
        self.assertTrue((volume > 0).all())
        self.assertAlmostEqual(volume.sum(), 0.060**3, places=14)
        self.assertEqual(self.surface.vertices.shape, (866, 3))
        self.assertEqual(self.surface.faces.shape, (1728, 3))
        tri = self.surface.vertices[self.surface.faces]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        center = self.rest.mean(axis=0)
        self.assertTrue(((normal * (tri[:, 0] - center)).sum(axis=1) > 0).all())

    def test_support_areas_and_movement(self):
        expected = {"fixed_50": (91, 0.5), "fixed_25": (49, 0.25), "fixed_point": (1, 0.0)}
        for key in SUPPORTS:
            with self.subTest(support=key):
                mask = fixed_nodes(self.rest, key)[self.ids]
                count, fraction = expected.get(
                    key, (0, 0.0) if key.startswith("friction") else (169, 1.0)
                )
                q = np.repeat(self.surface.vertices[None], 30, axis=0)
                q[5:, ~mask, 0] += 0.002
                raw = dict(vertices=q, time_s=np.arange(30)/SOURCE_HZ, force=np.zeros((30, 3)))
                row = summarize(raw, self.actions[136], self.surface, mask)
                self.assertEqual(row["anchors"], count)
                self.assertAlmostEqual(row["fixed_fraction"], fraction)
                self.assertAlmostEqual(row["max_free_slip_mm"], 0 if count == 169 else 2)
                self.assertEqual(row["anchor_drift_mm"], 0)
        with self.assertRaises(ValueError):
            fixed_nodes(self.rest, "unknown")

    def test_catalogue_and_controller(self):
        self.assertEqual(len(self.actions), 150)
        self.assertEqual(sum(a.depth_m == 0.005 for a in self.actions), 75)
        for i, action in enumerate(self.actions):
            with self.subTest(action=i):
                held = action.prepare_s + action.ramp_s + 1/SOURCE_HZ
                self.assertAlmostEqual(action.target_depth(held), action.depth_m)
                self.assertAlmostEqual(action.target_depth(action.duration), -action.clearance_m)
                command = action.control(held, action.hover(), np.zeros(3))
                expected = -action.force_limit_n * np.asarray(action.loading_direction)
                np.testing.assert_allclose(command, expected, atol=1e-12)
                self.assertEqual(round(action.duration / DT), 232)
                self.assertEqual(round(action.duration * SOURCE_HZ), 29)

    def test_pose_transport(self):
        # A rigid rotation transports the face witness and its signed oblique ray.
        angle = 0.12
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        shift = np.array([0.002, 0.001, -0.004])
        start = self.surface.vertices
        moved = start @ rotation.T + shift
        for i in (0, 3, 14, 136):
            action = self.actions[i]
            pose = mapped_pose(action, self.surface, moved)
            np.testing.assert_allclose(pose.point, rotation @ action.point + shift, atol=1e-12)
            np.testing.assert_allclose(pose.normal, rotation @ action.normal, atol=1e-12)
            np.testing.assert_allclose(pose.hover(), rotation @ action.hover() + shift, atol=1e-12)
            self.assertAlmostEqual(
                np.linalg.norm(pose.hover() - pose.point - PROBE_RADIUS*np.array(pose.normal)),
                pose.clearance_m,
            )


@unittest.skipUnless(os.environ.get("NEWTON_LAB_GPU_TESTS") == "1", "Requires Newton and CUDA")
class NativeTests(unittest.TestCase):
    def test_two_independent_contacts(self):
        from ..camera import DenseCamera, Readout

        examples = Path(__file__).resolve().parents[2] / "examples"
        with np.load(examples / "object_0423.npz", allow_pickle=False) as record:
            x = record["truth_x"]
            actions = record["actions"][:2]
        with NewtonLab() as lab:
            camera = DenseCamera(lab.surface)
            readout = Readout()
            # The GPU contact solver varies across repeated runs. Check the
            # mechanics and observation contract for both side and top loading.
            for action in actions:
                raw, pose = lab.contact(x, action)
                self.assertEqual(raw["vertices"].shape, (30, 866, 3))
                self.assertEqual(raw["applied_force"].shape, (232, 3))
                self.assertLessEqual(
                    np.linalg.norm(raw["applied_force"], axis=1).max(), pose.force_limit_n + 1e-7
                )
                self.assertGreater(raw["settle_min_det"], 0)
                self.assertLessEqual(raw["settled_speed_mm_s"], 0.5)
                self.assertLessEqual(raw["settle_change_mm"], 0.05)
                self.assertLessEqual(abs(raw["settle_reaction_n"] / raw["weight_n"] - 1), 0.01)
                self.assertLess(raw["anchor_drift_mm"], 1e-4)
                self.assertGreaterEqual(raw["clear_hover_gap_m"], 0.002)
                np.testing.assert_array_equal(raw["reference"], raw["vertices"][0])
                np.testing.assert_allclose(raw["probe"][0], pose.hover(), atol=1e-7)
                self.assertEqual(raw["valid_hold"], 4)
                obs = camera.measure(raw, pose)
                np.testing.assert_allclose(obs["hold_time_s"], np.arange(15, 19) / SOURCE_HZ)
                depth = PROBE_RADIUS - (obs["probe_m"] - pose.point) @ pose.normal
                self.assertTrue((depth > 0).all())
                self.assertTrue(((obs["force_n"] @ pose.normal) > 0.01).all())
                self.assertGreaterEqual(readout.visibility(action, obs), 0.85)
                self.assertGreater(np.linalg.norm(obs["displacement"][obs["visible"]]), 0)


if __name__ == "__main__":
    unittest.main()
