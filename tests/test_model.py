"""Cross-check each released forward model using the archived 0423 path."""
import unittest
import numpy as np

from deformation.model import ROOT, VERSIONS, ideal_information, load_model
from deformation.verify import verify_files, verify_scores


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT / "examples/object_0423.npz", allow_pickle=False) as f:
            cls.a = f["actions"]
            cls.y = f["observations"]
            cls.x = f["truth_x"]

    def test_every_parameter_hash(self):
        verify_files()

    def test_paired_intervals(self):
        verify_scores()

    def test_ideal(self):
        gram = ideal_information(136)
        self.assertEqual(gram.shape, (216, 216))
        np.testing.assert_array_equal(gram, gram.T)
        self.assertGreater(np.linalg.eigvalsh(gram)[0], -1e-8)
        self.assertGreater(np.trace(gram), 0)

    def test_joint_and_conditionals(self):
        for version in VERSIONS[1:]:
            with self.subTest(version=version):
                joint = load_model(version, self.a)
                np.testing.assert_allclose(joint.covariance, joint.covariance.T, atol=1e-10)
                np.linalg.cholesky(joint.covariance)
                last_mean, last_cov = joint.conditional_prediction(self.x, self.y[:-1])
                residual = self.y[-1] - last_mean
                quadratic = residual @ np.linalg.solve(last_cov, residual)
                log_last = -0.5 * (quadratic + np.linalg.slogdet(last_cov)[1] + 16 * np.log(2*np.pi))
                prefix = load_model(version, self.a[:-1])
                self.assertAlmostEqual(joint.log_likelihood(self.x, self.y),
                                       prefix.log_likelihood(self.x, self.y[:-1]) + log_last, places=8)

    def test_version_invariants(self):
        g, k, n = [load_model(v, self.a[:3]) for v in ("gravity", "k", "delta_h")]
        np.testing.assert_array_equal(g.H, k.H)
        for j in range(3):
            s = slice(16*j, 16*j+16)
            np.testing.assert_allclose(k.covariance[s, s], g.covariance[s, s])
        self.assertFalse(np.allclose(k.covariance[16:, :16], g.covariance[16:, :16]))
        np.testing.assert_array_equal(k.covariance, n.covariance)
        np.testing.assert_allclose(k.H.sum(2), n.H.sum(2), atol=1e-10)
        self.assertFalse(np.allclose(k.H, n.H))
        for h in ("o", "n"):
            old, new = [load_model(v + h, self.a[:3]) for v in ("o", "n")]
            np.testing.assert_array_equal(old.H, k.H)
            np.testing.assert_array_equal(new.H, n.H)
            np.testing.assert_array_equal(old.covariance, new.covariance)

    def test_bad_inputs(self):
        for path in ([136, 136], [0], [-1], [150], [136.25], []):
            with self.assertRaises(ValueError):
                load_model("delta_h", path)
        m = load_model("delta_h", [136])
        with self.assertRaises(ValueError):
            m.predict(np.ones(215))
        with self.assertRaises(ValueError):
            m.log_likelihood(self.x, np.full((1, 16), np.nan))
        mean, cov = m.conditional_prediction(self.x, np.empty((0, 16)))
        np.testing.assert_allclose(mean, m.predict(self.x)[0])
        np.testing.assert_array_equal(cov, m.covariance)


if __name__ == "__main__":
    unittest.main()
