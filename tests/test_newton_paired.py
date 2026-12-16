"""CPU tests for the paired routing, measurement cache and restart checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from newton_lab import paired
from newton_lab.backend import exterior, load_actions, make_mesh
from newton_lab.camera import DenseCamera, Readout


class StaticScene:
    """Stationary, undeformed test fixture. No Newton installation required."""
    def __init__(self):
        self.calls = []
        self.actions = load_actions()
        _, self.surface = exterior(*make_mesh())

    def contact(self, x, a):
        self.calls.append((int(x[0]), int(a)))
        pose = self.actions[a]
        t = pose.prepare_s + pose.ramp_s + np.arange(1, 5) / 24
        surface = self.surface.vertices
        return dict(time_s=t, vertices=np.stack([surface] * 4), reference=surface,
                    force=np.zeros((4, 3)), probe=np.stack([pose.hover()] * 4),
                    settle_last=np.array([1., 0., 0., 2.]), settle_min_det=1.,
                    contact_point_m=pose.point, contact_normal=pose.normal,
                    direction=pose.loading_direction, nominal_depth_m=pose.depth_m,
                    clear_hover_gap_m=.004), pose


class PairedTests(unittest.TestCase):
    def test_fresh_pair_and_resume(self):
        order = paired.pairs()
        np.testing.assert_array_equal(order[0], [215, 496])
        np.testing.assert_array_equal(order[52], [523, 423])
        ids = order[0]
        fields = np.broadcast_to(ids[:, None], (2, 216))
        lab = StaticScene()
        camera, readout = DenseCamera(lab.surface), Readout()

        def infer(plan, world, cov, seed, observe, column, mode, path):
            obj = (seed - paired.hr.SEED - 100000) // 20
            start = plan + int(obj == ids[1])
            seq = paired.cigi.D[start:start+12] if path is None else path
            measurements = np.stack([observe(a) for a in seq])
            result = dict(actions=seq, observed=measurements)
            if path is None:
                result["choice"] = np.repeat(seq[:, None], 4, axis=1)
            return result

        # Exercise the actual ten-arm routing and two-camera projection.
        ops = dict(O=0, N=4)
        with patch.object(paired.hr.cr, "infer", infer):
            data = paired.acquire(0, ids, fields, lab, camera, readout, (ops, ops, None))
        self.assertEqual(len(lab.calls), len(set(lab.calls)))
        self.assertEqual(len(lab.calls), len(data["action_id"]))
        for j, i in enumerate(ids):
            noise = readout.noise_bank(paired.hr.SEED, i)
            for arm in paired.hr.ARMS:
                actions = data[arm + "_actions"][j]
                np.testing.assert_allclose(data[arm + "_observed"][j], noise[actions], atol=1e-9)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            run = paired.prepare(out, {"seed": 123}, {"executor": "unit-test"})
            paired.commit_pair(out, 0, ids, data, run)
            loaded = paired.load_pair(out, 0, ids, run)
            np.testing.assert_array_equal(data["observation"], loaded["observation"])
            with self.assertRaises(ValueError):
                paired.load_pair(out, 0, ids, "different-run")
            path = paired.pair_folder(out, 0) / "data.npz"
            with path.open("ab") as f:
                f.write(b"damage")
            with self.assertRaises(ValueError):
                paired.load_pair(out, 0, ids, run)

    def test_unrelated_results_and_partial_scoring_are_rejected(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            design = {"seed": 1}
            run = paired.prepare(out, design, {"backend": 1})
            self.assertEqual(paired.prepare(out, design), run)
            with self.assertRaises(ValueError):
                paired.prepare(out, design, {"backend": 2})
            with self.assertRaises(ValueError):
                paired.prepare(out, {"seed": 2}, {"backend": 1})
            with self.assertRaisesRegex(ValueError, "384 pairs"):
                paired.score(out, design, None, None, paired.pairs())
            self.assertFalse((out / "result.json").exists())


if __name__ == "__main__":
    unittest.main()
