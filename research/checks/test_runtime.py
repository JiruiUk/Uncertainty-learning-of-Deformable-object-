"""Portable regression checks on the released archives and SMC controller."""
import json
import unittest

import numpy as np
import torch

from .. import calibration, cigi_route, fem, smc
from ..early import EarlyFilter, unpack_gram
from ..runtime import ROOT, SEED_0423, make_filter


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        with np.load(ROOT / "examples" / "object_0423.npz", allow_pickle=False) as z:
            cls.ids, cls.obs = z["actions"], z["observations"]

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_early_versions(self):
        for version in ("ideal", "direct", "bias", "gravity"):
            with self.subTest(version=version):
                model = EarlyFilter(version)
                a = model.choose()
                self.assertIn(a, range(150))
                reading = np.zeros(216) if version == "ideal" else model.model.mu[a]
                p = model.update(a, reading)
                self.assertTrue(np.all((p >= 0) & (p <= 1)))

    def test_fem(self):
        actions = json.loads((ROOT / "weights" / "actions.json").read_text(encoding="utf-8-sig"))
        a = self.ids[0]
        output = fem.Operators([actions[a]]).out[0]
        with np.load(ROOT / "weights" / "ideal.npz", allow_pickle=False) as ideal:
            G = unpack_gram(ideal["gram"][a])
            np.testing.assert_allclose(output["ideal"], G, rtol=1e-6, atol=1e-7)
        with np.load(ROOT / "weights" / "gravity.npz", allow_pickle=False) as model:
            np.testing.assert_array_equal(output["index"], model[f"index_{a}"])
            # The sign of a QR column may vary across LAPACK implementations.
            np.testing.assert_allclose(abs(output["basis"]), abs(model[f"basis_{a}"]), atol=1e-6)

    def test_shared_bias(self):
        calibration.check_joint(8)

    def test_invalid_input(self):
        f = make_filter()
        for action, reading in [(0, self.obs[0]), (136, np.ones(15)), (136, np.full(16, np.nan))]:
            with self.assertRaises(ValueError):
                f.update(action, reading)
        self.assertEqual(f.actions, [])

    def test_k_preserves_first_update(self):
        before = make_filter("gravity")
        after = make_filter("k")
        self.assertEqual(before.choose(), after.choose())
        a, y = self.ids[0], self.obs[0]
        np.testing.assert_array_equal(before.update(a, y), after.update(a, y))
        with self.assertRaises(ValueError):
            before.update(a, y)
        self.assertNotEqual(before.choose(), a)

    def test_original_controller_replay(self):
        """Compare the portable adapter with every original conditional update."""
        f = make_filter()
        rows = dict(zip(self.ids, self.obs))
        ref = cigi_route.infer(f.scorer, f.world, f.covariance, SEED_0423,
                               rows.__getitem__, 19, path=self.ids)
        for k, (a, y) in enumerate(zip(self.ids, self.obs), 1):
            self.assertNotIn(f.choose(), f.actions)
            p = f.update(a, y)
            self.assertEqual(p.shape, (216,))
            np.testing.assert_allclose(p, ref[f"prob_{k}"], atol=1e-6)
            self.assertTrue(np.all((p >= 0) & (p <= 1)))
        with self.assertRaises(RuntimeError):
            f.choose()

    def test_named_configurations(self):
        from deformation import load_model
        from research.blind_contact import indices

        ids = self.ids[:2]
        ix = indices(ids)
        for version in ("oo", "on", "no", "nn"):
            with self.subTest(version=version):
                f = make_filter(version)
                expected = load_model(version, ids)
                np.testing.assert_allclose(f.world.H[ids], expected.H)
                np.testing.assert_allclose(f.covariance[np.ix_(ix, ix)], expected.covariance)
                self.assertTrue(np.isfinite(f.update(ids[0], self.obs[0])).all())
        with self.assertRaises(ValueError):
            make_filter("nn", covariance=np.eye(16))

    def test_crossed_covariance(self):
        with np.load(ROOT / "weights" / "hcov.npz", allow_pickle=False) as archive:
            f = make_filter("delta_h", covariance=archive["N"])
            np.testing.assert_array_equal(f.covariance, archive["N"])
        self.assertTrue(np.isfinite(f.update(self.ids[0], self.obs[0])).all())

    def test_lut(self):
        f = make_filter()
        torch.testing.assert_close(smc.entropy_table(), f.state.engine.lut)
