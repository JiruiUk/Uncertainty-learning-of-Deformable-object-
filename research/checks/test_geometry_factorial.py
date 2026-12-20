"""Offline checks for the in-progress experiment. These are synthetic data only."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.geometry import factorial as f


class FactorialChecks(unittest.TestCase):
    def test_model_and_mesh_inputs(self):
        fields, rows, audit = f.read_inputs()
        self.assertEqual(len(rows), 32*4)
        self.assertEqual(audit["tets"], 10368)
        np.testing.assert_array_equal(np.bincount(fields["top"]//20), [8, 24])
        np.testing.assert_allclose(audit["total_volume_cm3"], 216)

    def test_synthetic_block_and_integrity(self):
        class Oracle:
            visits = []

            def contact(self, x, a):
                self.visits.append((x[0], a))
                return dict(settle_last=np.ones(4), settle_min_det=.8, clear_hover_gap_m=.005,
                            nominal_depth_m=.005, contact_point_m=np.zeros(3),
                            contact_normal=np.array([0.,0.,1.]), direction=np.array([0.,0.,1.])), None

            def measure(self, raw, pose):
                return dict(displacement=np.zeros((2,720,2)), visible=np.ones((2,720), bool))

        fields, _, _ = f.read_inputs()
        lab = Oracle()
        x, actions = fields["x"][0], fields["actions"]
        block = f.record_block(lab, lab, x, actions)
        self.assertEqual(lab.visits, [(field[0], a) for field in x for a in actions])
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "block_00.npz"
            np.savez_compressed(path, **block, x=x, actions=actions)
            path.with_suffix(".sha256").write_text(f.digest(path.read_bytes()))
            saved = f.load_block(path, fields, 0)
            np.testing.assert_array_equal(saved["visible"], block["visible"])
            with self.assertRaises(AssertionError):
                f.load_block(path, fields, 1)
            with self.assertRaises(FileNotFoundError):
                f.score(Path(work), fields, [], {})
            path.with_suffix(".sha256").write_text("mismatch")
            with self.assertRaises(ValueError):
                f.load_block(path, fields, 0)
