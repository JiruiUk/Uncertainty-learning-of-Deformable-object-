"""Check the optional acquisition adapter with a synthetic sensor."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from newton_lab.matched import capture, load_inputs


class MatchedCapture(unittest.TestCase):
    def test_record_order_and_duplicate(self):
        x, actions = load_inputs(0)
        state = []

        class Lab:
            def contact(self, material, action):
                state.append((material, action))
                return {'settle_last': np.array([1,0,0,1])}, action

        class Camera:
            def measure(self, raw, pose):
                return dict(hold_time_s=np.arange(4), force_n=np.zeros((4,3)),
                            probe_m=np.zeros((4,3)), visible=np.ones((2,720),bool),
                            displacement=np.zeros((2,720,2)))

        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)/'group_00.npz'
            capture(Lab(), Camera(), 0, x, actions, dest)
            self.assertEqual(len(state),204)
            np.testing.assert_array_equal(state[7*12][0],state[16*12][0])
            with np.load(dest, allow_pickle=False) as record:
                np.testing.assert_array_equal(record['action_id'],np.tile(actions,(17,1)))
                self.assertEqual(record['time_s'].shape,(17,12,4))
                self.assertEqual(record['object_id'][-1,-1],16)
                self.assertEqual(record['material_sha'][7,0],record['material_sha'][16,0])
            with self.assertRaises(FileExistsError):
                capture(Lab(), Camera(), 0, x, actions, dest)
            self.assertEqual(len(state),204)
