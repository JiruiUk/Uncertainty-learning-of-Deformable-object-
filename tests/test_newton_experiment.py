"""Offline checks of the live CLI, inference adapter and action budget."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from newton_lab.experiment import controller, material, parse, schedule, update
from newton_lab.reference import EXAMPLES


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.args = ["--out", str(Path(t.name) / "out")]

    def test_depth_and_budget(self):
        for flags in (["--actions", "0"], ["--actions", "136", "136"],
                      ["--presses", "13"], ["--policy", "ig", "--model", "nn"],
                      ["--material", "boundary", "--object-id", "8"],
                      ["--actions", "16", "--presses", "3"]):
            with self.subTest(flags=flags), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse(self.args + flags)
        args = parse(self.args + ["--model", "direct", "--actions", "0", "1"])
        self.assertEqual(args.support, "zero_g")
        self.assertEqual(schedule(args), [0, 1])
        self.assertEqual(args.presses, 2)

    def test_random_path_pairing(self):
        common = self.args + ["--material", "boundary", "--object-id", "1", "--policy", "random"]
        a = parse(common + ["--presses", "12"])
        b = parse(common + ["--support", "fixed_25", "--presses", "24"])
        self.assertEqual(a.model, b.model)
        np.testing.assert_array_equal(schedule(a), schedule(b)[:12])
        np.testing.assert_array_equal(material(a)[0], material(b)[0])
        self.assertEqual(len(set(schedule(b))), 24)

    def test_independent_scoring(self):
        torch.set_num_threads(2)
        with np.load(EXAMPLES / "object_0423.npz", allow_pickle=False) as z:
            a, y, x, mask = z["actions"][0], z["observations"][0], z["truth_x"], z["truth_mask"]
        for version in ("bias", "delta_h"):
            f, g = [controller(version, 41, 0) for _ in range(2)]
            record = dict(observation=y, sensor=np.eye(16))
            first, p = update(version, f, record, a, x, mask)
            second, q = update(version, g, record, a, x * 0, mask & False)
            self.assertIsNotNone(first["ap"])
            self.assertIsNone(second["ap"])
            self.assertLessEqual(first["coverage90"], 1)
            self.assertGreaterEqual(first["coverage90"], 0)
            np.testing.assert_array_equal(p["probability"], q["probability"])
            self.assertEqual(f.choose(), g.choose())


if __name__ == "__main__":
    unittest.main()
