"""Local checks. Run from the repository root:

    python -m unittest discover -s tests -v

These test CODE correctness (maths vs. hand calculation, limiting cases,
properties, shapes, no input mutation). They do not show that the channel
model is realistic -- that is a modelling question, see README limitations.
"""
import unittest

import numpy as np

from src import baseline as B
from src import modified as M
from src import data as D
from src.metrics import nmse, bootstrap_mean_ci


class HandComputed(unittest.TestCase):
    """N=2, R=diag(3,1), sigma^2=1, z=[1,1]: gains 3/4 and 1/2 by hand."""

    def setUp(self):
        self.R = np.diag([3.0, 1.0]).astype(complex)
        self.z = np.array([[1.0, 1.0]], dtype=complex)

    def test_full_rank(self):
        vals, vecs = B.eig_desc(self.R)
        est = B.build_estimator(vals, vecs, 1.0, 2)
        np.testing.assert_allclose(est.apply(self.z), [[0.75, 0.5]], atol=1e-12)

    def test_rank_one_zeroes_discarded_direction(self):
        vals, vecs = B.eig_desc(self.R)
        est = B.build_estimator(vals, vecs, 1.0, 1)
        np.testing.assert_allclose(est.apply(self.z), [[0.75, 0.0]], atol=1e-12)

    def test_shrinkage_by_hand(self):
        # lam=(3,1), mean=2, alpha=0.5 -> (2.5, 1.5); gains 2.5/3.5, 1.5/2.5
        v = M.shrink_values(np.array([3.0, 1.0]), 0.5)
        np.testing.assert_allclose(v, [2.5, 1.5])
        vals, vecs = B.eig_desc(self.R)
        est = M.build_shrunk_estimator(vals, vecs, 1.0, 2, 0.5)
        np.testing.assert_allclose(est.apply(self.z), [[2.5 / 3.5, 1.5 / 2.5]], atol=1e-12)

    def test_nmse_by_hand(self):
        H = np.array([[1.0, 1.0]], dtype=complex)
        Hh = np.array([[1.0, 0.0]], dtype=complex)
        self.assertAlmostEqual(nmse(Hh, H), 0.5)


class LimitingCasesAndProperties(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        F, p, self.R = D.channel_model(N=32, paths=6)
        self.H = D.draw_channels(rng, F, p, 40)
        self.Z = self.H + D.complex_noise(rng, self.H.shape, 0.1)
        self.vals, self.vecs = B.eig_desc(self.R)

    def test_full_rank_equals_dense_solve(self):
        est = B.build_estimator(self.vals, self.vecs, 0.1, 32)
        np.testing.assert_allclose(est.apply(self.Z),
                                   B.dense_lmmse(self.R, 0.1, self.Z), atol=1e-8)

    def test_zero_noise_limit_returns_ls_on_support(self):
        # sigma^2 -> 0 and full rank on a full-rank R: estimator -> identity
        Rfull = np.eye(8, dtype=complex) * 2.0
        vals, vecs = B.eig_desc(Rfull)
        z = np.arange(8, dtype=complex)[None, :]
        est = B.build_estimator(vals, vecs, 1e-12, 8)
        np.testing.assert_allclose(est.apply(z), z, atol=1e-9)

    def test_alpha_zero_is_baseline(self):
        a = B.build_estimator(self.vals, self.vecs, 0.1, 6).apply(self.Z)
        b = M.build_shrunk_estimator(self.vals, self.vecs, 0.1, 6, 0.0).apply(self.Z)
        np.testing.assert_array_equal(a, b)

    def test_alpha_one_is_flat_gain(self):
        v = M.shrink_values(self.vals, 1.0)
        np.testing.assert_allclose(v, v.mean())

    def test_trace_preserved_by_shrinkage(self):
        for a in (0.0, 0.3, 1.0):
            self.assertAlmostEqual(M.shrink_values(self.vals, a).sum(), self.vals.sum())

    def test_gains_between_zero_and_one(self):
        est = B.build_estimator(self.vals, self.vecs, 0.1, 10)
        self.assertTrue(np.all(est.gains >= 0) and np.all(est.gains <= 1))

    def test_eigenvalues_nonnegative_sorted_orthonormal(self):
        S = B.sample_covariance(self.H)  # rank <= 40 but also rank-deficient
        vals, vecs = B.eig_desc(S)
        self.assertTrue(np.all(vals >= 0))
        self.assertTrue(np.all(np.diff(vals) <= 1e-12))
        np.testing.assert_allclose(vecs.conj().T @ vecs, np.eye(32), atol=1e-10)

    def test_true_covariance_structure(self):
        F, p, R = D.channel_model(N=32, paths=6)
        np.testing.assert_allclose(p.sum(), 1.0)
        np.testing.assert_allclose(R, R.conj().T, atol=1e-12)
        self.assertEqual(np.linalg.matrix_rank(R, tol=1e-8), 6)

    def test_generated_channels_match_covariance(self):
        rng = np.random.default_rng(0)
        F, p, R = D.channel_model(N=16, paths=4)
        H = D.draw_channels(rng, F, p, 20000)
        Rh = B.sample_covariance(H)
        self.assertLess(np.linalg.norm(Rh - R) / np.linalg.norm(R), 0.05)

    def test_ls_with_unit_modulus_pilots(self):
        x = np.exp(1j * np.linspace(0, 3, 5))
        h = np.arange(1, 6, dtype=complex)[None, :]
        np.testing.assert_allclose(B.ls_estimate(h * x[None, :], x), h)


class ShapesFinitenessMutation(unittest.TestCase):
    def test_shapes_finite_and_no_mutation(self):
        rng = np.random.default_rng(3)
        F, p, R = D.channel_model(N=24, paths=5)
        H = D.draw_channels(rng, F, p, 12)
        Z = H + D.complex_noise(rng, H.shape, 0.2)
        Hcopy, Zcopy = H.copy(), Z.copy()
        Rh = B.sample_covariance(H)
        Rcopy = Rh.copy()
        vals, vecs = B.eig_desc(Rh)
        vcopy = vals.copy()
        r, _ = B.select_rank(vals, vecs, 0.2, Z, H, [1, 3, 5, 24])
        a, r2, _ = M.select_alpha_rank(vals, vecs, 0.2, Z, H, [1, 3, 5, 24], [0, 0.2, 0.5])
        out = M.build_shrunk_estimator(vals, vecs, 0.2, r2, a).apply(Z)
        self.assertEqual(out.shape, Z.shape)
        self.assertTrue(np.all(np.isfinite(out)))
        for orig, copy in ((H, Hcopy), (Z, Zcopy), (Rh, Rcopy), (vals, vcopy)):
            np.testing.assert_array_equal(orig, copy)

    def test_rank_deficient_sample_covariance_is_finite(self):
        rng = np.random.default_rng(4)
        F, p, R = D.channel_model(N=64, paths=8)
        H = D.draw_channels(rng, F, p, 4)  # S=4 < paths
        vals, vecs = B.eig_desc(B.sample_covariance(H))
        Z = H + D.complex_noise(rng, H.shape, 0.1)
        for r in (1, 4, 64):
            self.assertTrue(np.all(np.isfinite(B.build_estimator(vals, vecs, 0.1, r).apply(Z))))

    def test_invalid_arguments_raise(self):
        with self.assertRaises(ValueError):
            M.shrink_values(np.ones(3), 1.5)
        with self.assertRaises(ValueError):
            B.build_estimator(np.ones(3), np.eye(3), 0.1, 0)
        with self.assertRaises(ValueError):
            nmse(np.zeros((2, 3)), np.zeros((2, 4)))


class SplitsAreIndependent(unittest.TestCase):
    def test_reproducible_and_distinct_streams(self):
        kw = dict(N=16, model=dict(paths=4), S=5, V=6, Q=7, noise_var=0.1)
        a = D.make_replicate(np.random.SeedSequence([1, 2]), **kw)
        b = D.make_replicate(np.random.SeedSequence([1, 2]), **kw)
        np.testing.assert_array_equal(a["test_H"], b["test_H"])  # reproducible
        self.assertFalse(np.allclose(a["calib_H"][:5], a["val_H"][:5]))
        self.assertFalse(np.allclose(a["val_H"][:5], a["test_H"][:5]))

    def test_bootstrap_ci_contains_mean(self):
        v = np.random.default_rng(0).normal(size=30)
        m, lo, hi = bootstrap_mean_ci(v, np.random.default_rng(1))
        self.assertTrue(lo <= m <= hi)


if __name__ == "__main__":
    unittest.main()
