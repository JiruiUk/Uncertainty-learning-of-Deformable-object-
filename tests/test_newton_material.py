"""CPU checks for the material generator and the transfer to Newton."""
import unittest
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from newton_lab.material import blind_panel, gravity_panel, make_material, tet_cells, young_pa


class TestNewtonMaterial(unittest.TestCase):
    def test_reference_is_regenerated(self):
        root = Path(__file__).resolve().parents[1]
        x, mask = make_material("0423")
        with np.load(root / "examples/object_0423.npz", allow_pickle=False) as record:
            np.testing.assert_array_equal(mask, record["truth_mask"])
            np.testing.assert_allclose(x, record["truth_x"], rtol=0, atol=1e-9)
        fields, masks = blind_panel()
        self.assertEqual(fields.shape, (768, 216))
        self.assertEqual(masks.any(axis=1).sum(), 530)
        np.testing.assert_array_equal(mask, masks[423])
        np.testing.assert_array_equal(x, fields[423])

    def test_conditioned_examples_share_the_same_background(self):
        background, empty = make_material("null", 24)
        self.assertFalse(empty.any())
        for mode in ("single", "multiple"):
            x, mask = make_material(mode, 24)
            self.assertEqual(x.shape, (216,))
            count = label(mask.reshape(6, 6, 6))[1]
            self.assertTrue(count == 1 if mode == "single" else count >= 2)
            np.testing.assert_array_equal(x[~mask], background[~mask])
            self.assertTrue(np.all(x[mask] > background[mask]))
            np.testing.assert_array_equal(x, make_material(mode, 24)[0])
        prior, _ = make_material("prior", 24)
        np.testing.assert_array_equal(prior, make_material("prior", 24)[0])

    def test_gravity_strata(self):
        x, mask = gravity_panel(24, 12, 13004101)
        self.assertEqual(x.shape, (24, 216))
        np.testing.assert_array_equal(mask.any(axis=1), np.arange(24) < 12)
        self.assertFalse(gravity_panel(2, 0, 10)[1].any())
        with self.assertRaises(ValueError):
            gravity_panel(3, 4, 1)

    def test_centroid_order_and_units(self):
        # Corners anchor the 60 mm rest bounding box. The first four
        # tetrahedra step once in z, y and x respectively.
        centers = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0], [5, 5, 5]])
        points = (centers + .5) * .01
        offsets = .001 * np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]])
        rest = (points[:, None] + offsets).reshape(-1, 3)
        rest = np.vstack([rest, [0., 0., 0.], [.06, .06, .06]]) - [.03, .03, 0.]
        cells = tet_cells(rest, np.arange(20).reshape(5, 4))
        np.testing.assert_array_equal(cells, [0, 1, 6, 36, 215])
        x, mask = make_material("uniform")
        self.assertFalse(mask.any())
        x[6] = np.log(2)
        np.testing.assert_allclose(young_pa(x, cells), [10000, 10000, 20000, 10000, 10000])

    def test_reject_invalid_input(self):
        with self.assertRaises(ValueError):
            make_material("unknown")
        with self.assertRaises(ValueError):
            young_pa(np.zeros(215), [0])
        with self.assertRaises(ValueError):
            young_pa(np.full(216, np.nan), [0])
        with self.assertRaises(ValueError):
            young_pa(np.zeros(216), [-1])


if __name__ == "__main__":
    unittest.main()
