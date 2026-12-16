"""Check that the offline viewer includes every unmodified state in order."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from newton_lab.view import export


class ViewerTests(unittest.TestCase):
    def test_trajectory_and_timing(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            np.savez(folder / "surface.npz", fixed=[True, False, True],
                     faces=[[0, 1, 2]], radius=.009)
            times = np.arange(30) / 24
            nodes = np.random.default_rng(51).normal(size=(30, 3, 3)) * .01
            probe = nodes[:, 1, :]
            force = nodes[:, 2, :]
            np.savez(folder / "press_01.npz", time_s=times, vertices=nodes, probe=probe,
                     force=force, contact_normal=[0., 0., 1.], action=136)
            page = export(folder, 1).read_text(encoding="utf-8")
            data = json.loads(page.split("const d=", 1)[1].split(";", 1)[0])
            np.testing.assert_array_equal(data["time"], times)
            np.testing.assert_array_equal(data["xyz"], nodes * 1000)
            np.testing.assert_array_equal(data["probe"], probe * 1000)
            np.testing.assert_array_equal(data["normal_force"], force[:, 2])
            self.assertEqual(data["fixed"], [0, 2])
            self.assertIn("1000/6", page)
            self.assertIn('type="range"', page)
            self.assertNotIn("/*DATA*/", page)
            self.assertNotIn("<script src=", page)
