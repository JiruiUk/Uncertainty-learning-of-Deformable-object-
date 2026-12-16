"""Numerical checks for the historical fixed-base models."""
from importlib.util import find_spec
from pathlib import Path
import unittest

import numpy as np

from . import newton_fit
from .actions import HIGH, LOW, energy_kernels, make_actions
from .scalar import build

WEIGHTS = Path(__file__).parent / "weights"
PATH = [0, 4, 28, 97, 111, 149]


class CalibrationTests(unittest.TestCase):
    def test_numeric_archives(self):
        files = list(WEIGHTS.glob("*.npz"))
        self.assertGreaterEqual(len(files), 14)
        for file in files:
            with np.load(file, allow_pickle=False) as archive:
                for key in archive.files:
                    self.assertTrue(np.isfinite(archive[key]).all(), (file.name, key))

    def test_physical_kernels(self):
        actions = make_actions(LOW, HIGH)
        self.assertEqual(len(actions), 150)
        kernels = energy_kernels(actions, LOW, HIGH)
        with np.load(WEIGHTS / "scalar.npz", allow_pickle=False) as frozen:
            for name in ("cell", "smooth"):
                np.testing.assert_allclose(kernels[name], frozen[name], atol=1e-12)
                np.testing.assert_allclose(kernels[name].sum(1), 1.)

    def test_historical_prior_receipt(self):
        p = build()
        self.assertEqual(len(p.components), 6)
        gain = p.information(samples=1024)
        # Four entries of the archived Dec 5 prior receipt, in nats.
        np.testing.assert_allclose(gain[[0, 10, 100, 149]],
                                   [.89109550, .51743550, .78891968, .68875935],
                                   atol=2e-6)
        p.condition([0, 4], [9.5, 9.8])
        self.assertEqual(p.mean.shape, (216,))
        lower, upper = p.intervals()
        self.assertTrue(np.all(lower < upper))
        self.assertEqual(len(p.bias_posterior()), 6)
        np.linalg.cholesky(p.covariance)

    def test_weighted_calibration(self):
        rng = np.random.default_rng(10)
        X = rng.normal(size=(18, 6, 4))
        y = rng.normal(size=(18, 6, 9))
        d = dict(X=X, y=y, weights=np.ones(18), actions=rng.integers(150, size=(18, 6)),
                 cal=np.arange(18) >= 10, fit=np.arange(18) < 12, name=np.arange(18),
                 L=np.broadcast_to(np.eye(9), (18, 6, 9, 9)))
        par = newton_fit.ridge(X[:12], y[:12], np.ones(12))
        pilot = newton_fit.fit_mean(X[:12], y[:12])
        np.testing.assert_allclose(newton_fit.mean(par, X), newton_fit.predict_mean(pilot, X))
        law = newton_fit.calibration(d, par)
        np.linalg.cholesky(law["covariance"])
        self.assertGreaterEqual(np.linalg.eigvalsh(law["object_cov"]).min(), -1e-10)
        self.assertTrue((law["depth_scale"] > 0).all())


@unittest.skipUnless(find_spec("torch"), "Install PyTorch for recurrent and particle tests")
class EmulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from .emulator import Forward
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.f = Forward()
        cls.z = np.zeros((1, 343))

    @classmethod
    def tearDownClass(cls):
        import torch
        torch.set_num_threads(cls.threads)

    def test_uniform_stiffness_shift(self):
        h = np.zeros((1, 8))
        h[:, 0] = 1
        F = self.f.rom.features(self.z, h).numpy()
        F2 = self.f.rom.features(self.z + .65, h).numpy()
        np.testing.assert_allclose(F2[:, :, 0] - F[:, :, 0], .65, atol=1e-10)
        np.testing.assert_allclose(F2[:, :, 1:], F[:, :, 1:], atol=1e-10)

    def test_emulator_checkpoints_and_loss(self):
        import torch
        from .emulator import arrays, network, training_loss
        z = torch.as_tensor(self.z)
        h = torch.tensor([[1., 0., 0., 0., 0., 0., 0., 0.]])
        F = self.f.rom.features(z, h)
        a = torch.tensor([PATH])
        for version in ("initial", "75", "100", "150", "158"):
            model = network(version)
            pred = model.rollout(z, h, F, a)[0]
            self.assertEqual(pred.shape, (1, 6, 32))
            loss = training_loss(model, pred, torch.zeros_like(pred), a,
                                 torch.as_tensor(arrays("sensor")["R"]))
            loss.backward()
            self.assertTrue(torch.isfinite(model.cell.weight_hh.grad).all())

    def test_head_variants(self):
        outputs = {}
        for version in ("mpm", "mpm_error", "mpm_recalibrated", "pilot", "dev150", "dev450", "depth", "object", "policy"):
            mean, cov = self.f.evaluate(self.z, PATH, version=version)
            self.assertEqual(mean.shape, (1, 6, 9))
            self.assertEqual(cov.shape[-2:], (54, 54))
            np.linalg.cholesky(cov)
            outputs[version] = mean, cov
        np.testing.assert_allclose(outputs["policy"][0][0, :, 0],
                                   [.41754, .81931, .80816, .28701, .70808, .63678], atol=2e-5)
        np.testing.assert_allclose(outputs["depth"][0], outputs["dev450"][0])
        np.testing.assert_allclose(outputs["object"][0], outputs["dev450"][0])
        delta = outputs["object"][1] - outputs["depth"][1]
        self.assertGreaterEqual(np.linalg.eigvalsh(delta).min(), -1e-10)
        self.assertGreater(np.trace(delta), 0)

    def test_particle_replay(self):
        from .slab import Replay
        y = self.f.evaluate(self.z, PATH)[0][0]
        for arm in "ABC":
            replay = Replay(PATH, arm=arm, particles=8, seed=2, forward=self.f)
            for row in y[:2]:
                info = replay.observe(row)
                self.assertAlmostEqual(float(replay.w.sum()), 1.)
                self.assertGreater(info["ESS_final"], 0)
            mean, (lo, hi) = replay.estimate()
            self.assertEqual(mean.shape, (216,))
            self.assertTrue((lo <= hi).all())


if __name__ == "__main__":
    unittest.main()
