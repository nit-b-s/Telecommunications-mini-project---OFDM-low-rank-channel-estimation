"""BASELINE: low-rank LMMSE channel estimation (Edfors et al., 1998).

Model (per block, N subcarriers):  y = X h + n,  z = X^{-1} y = h + w,
E[w w^H] = sigma^2 I,  E[h h^H] = R.

LMMSE objective:   min_A E||h - A z||^2   ->   A = R (R + sigma^2 I)^{-1}.
With R = U diag(lam) U^H this is  h_hat = sum_j lam_j/(lam_j+sigma^2) u_j (u_j^H z);
the LOW-RANK version keeps only the r largest eigen-directions.

Row convention: blocks are rows, so Z has shape (Q, N) and
    H_hat = ((Z @ conj(U)) * gains) @ U.T      (U: (N, r), gains: (r,))
which equals U diag(gains) U^H z for each row z.

Here R is replaced by the sample covariance of S clean calibration channels
(declared simulation privilege) -- no true covariance is used by the baseline.
"""
from dataclasses import dataclass
import numpy as np

from .metrics import nmse


def ls_estimate(Y, pilots=None):
    """Least-squares estimate z = X^{-1} y. Y (Q, N); pilots (N,), |x_i| = 1.

    pilots=None means all-ones pilots (the track's setting), so z = y.
    Returns a new array; the input is not modified.
    """
    Y = np.asarray(Y)
    if pilots is None:
        return Y.copy()
    return Y / np.asarray(pilots)[None, :]


def sample_covariance(H):
    """Sample covariance (1/S) sum_s h_s h_s^H of clean channels H (S, N).

    Zero-mean model, so no mean is subtracted. Returns Hermitian (N, N).
    """
    S = H.shape[0]
    R = (H.T @ H.conj()) / S
    return 0.5 * (R + R.conj().T)


def eig_desc(R):
    """Eigendecomposition of Hermitian R: (values desc, >= 0), (vectors (N,N)).

    Tiny negative eigenvalues from round-off are clipped to zero (numerical
    safeguard, because R is positive semidefinite in theory).
    """
    vals, vecs = np.linalg.eigh(R)
    order = np.argsort(vals)[::-1]
    return np.maximum(vals[order], 0.0), vecs[:, order]


@dataclass(frozen=True)
class LowRankEstimator:
    """Precomputed rank-r estimator. U: (N, r) orthonormal, gains: (r,)."""
    U: np.ndarray
    gains: np.ndarray

    @property
    def rank(self):
        return self.U.shape[1]

    def apply(self, Z):
        """Estimate channels from LS observations Z (Q, N) -> (Q, N).

        Cost per block is O(N r). Z is not modified.
        """
        return ((Z @ self.U.conj()) * self.gains) @ self.U.T


def build_estimator(values, vectors, noise_var, rank, noise_scale=1.0):
    """Estimator from an eigendecomposition: gains lam_j / (lam_j + s*sigma^2).

    noise_scale=1 is the exact LMMSE gain (baseline). noise_scale != 1 is only
    used by the budget-matched `tuned diagonal loading' control.
    """
    if not (1 <= rank <= len(values)):
        raise ValueError("rank must be in 1..N")
    lam = values[:rank]
    gains = lam / (lam + noise_scale * noise_var)
    return LowRankEstimator(U=vectors[:, :rank], gains=gains)


def dense_lmmse(R, noise_var, Z):
    """Reference full-rank LMMSE  A = R (R + sigma^2 I)^{-1} via a linear solve.

    R (N, N), Z (Q, N) -> (Q, N). Used as an independent check of the
    eigen-decomposition implementation (and as the oracle with true R).
    """
    N = R.shape[0]
    M = R + noise_var * np.eye(N)
    # A M = R with M, R Hermitian  =>  A = solve(M, R)^H
    A = np.linalg.solve(M, R).conj().T
    return Z @ A.T


def select_rank(values, vectors, noise_var, Zval, Hval, rank_grid):
    """Pick the rank with the smallest validation NMSE.

    Returns (best_rank, scores dict rank -> NMSE). Ties go to the smaller rank.
    Uses ONLY validation data (never test truth).
    """
    scores = {}
    for r in sorted(set(int(r) for r in rank_grid)):
        est = build_estimator(values, vectors, noise_var, r)
        scores[r] = nmse(est.apply(Zval), Hval)
    best = min(scores, key=lambda r: (scores[r], r))
    return best, scores


def select_rank_and_noise_scale(values, vectors, noise_var, Zval, Hval,
                                rank_grid, scale_grid):
    """Budget-matched control: tune rank and a noise multiplier s (gain
    lam/(lam + s sigma^2)) on validation data. Same number of validation
    candidates as the shrinkage modification when the grids have equal size.
    """
    best, best_key = None, None
    for s in scale_grid:
        for r in sorted(set(int(r) for r in rank_grid)):
            est = build_estimator(values, vectors, noise_var, r, noise_scale=s)
            key = (nmse(est.apply(Zval), Hval), r, s)
            if best_key is None or key < best_key:
                best_key, best = key, (r, s)
    return best
