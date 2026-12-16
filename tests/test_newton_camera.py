"""CPU tests for physical marker tracking and calibrated observations."""
import unittest

import numpy as np

from newton_lab.backend import exterior, load_actions, make_mesh
from newton_lab.camera import DenseCamera, Readout
from newton_lab.reference import EXAMPLES, check


class CameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.surface = exterior(*make_mesh())
        cls.camera = DenseCamera(cls.surface)
        cls.pose = load_actions()[136]
        cls.readout = Readout()

    def trajectory(self):
        rest = self.surface.vertices
        return dict(reference=rest, time_s=np.arange(30)/24,
                    vertices=np.tile(rest, (30, 1, 1)), force=np.zeros((30, 3)),
                    probe=np.tile([0., 0., .16], (30, 1)))

    def test_prepress_reference_and_hold(self):
        raw = self.trajectory()
        raw["vertices"][0] += 0.001
        data = self.camera.measure(raw, self.pose)
        np.testing.assert_allclose(data["displacement"], 0., atol=1e-10)
        np.testing.assert_allclose(data["hold_time_s"], np.arange(15, 19)/24)
        self.assertEqual(data["visible"].shape, (2, 720))
        self.assertGreater(self.readout.visibility(136, data), .99)
        raw["vertices"][15:19, :, 2] += .001
        shifted = self.camera.measure(raw, self.pose)
        self.assertGreater(abs(shifted["displacement"]).max(), .5)
        raw["reference"] = raw["vertices"][15]
        np.testing.assert_allclose(self.camera.measure(raw, self.pose)["displacement"], 0., atol=1e-10)

    def test_noise_projection_and_visibility(self):
        data = self.camera.measure(self.trajectory(), self.pose)
        q = self.readout.encode(136, data, early_seed=(42, 1))
        np.testing.assert_allclose(q["observation"], q["noise"], atol=1e-10)
        np.testing.assert_allclose(q["sensor"], self.readout.R[136], atol=1e-10)
        data["visible"][:] = False
        with self.assertRaisesRegex(RuntimeError, "Insufficient"):
            self.readout.encode(136, data, early_seed=(42, 1))

    def test_all_twelve_archived_holds(self):
        with np.load(EXAMPLES / "tracks_0423.npz", allow_pickle=False) as tracks:
            self.assertEqual(tracks["displacement"].shape, (12, 2, 720, 2))
        check()


if __name__ == "__main__":
    unittest.main()
