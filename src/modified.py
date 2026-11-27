"""MODIFICATION: linear shrinkage of the finite-sample covariance estimate.

What changes relative to src/baseline.py (and ONLY this):
    baseline eigenvalues      lam_j            (of sample covariance R_hat)
    modified eigenvalues      lam_j' = (1 - alpha) lam_j + alpha * m,
                              m = trace(R_hat)/N = mean(lam)
i.e. R_shr = (1 - alpha) R_hat + alpha m I, alpha in [0, 1].
Because the target m*I shares every eigenvector with R_hat, the eigenvectors
are unchanged and the same eigh is reused: setup cost is identical, and
alpha = 0 reproduces the baseline exactly.

The gain then becomes  lam_j' / (lam_j' + sigma^2),  and alpha is selected on
validation data (together with the rank).

Inspiration: linear shrinkage covariance estimators, e.g. O. Ledoit and
M. Wolf, "A well-conditioned estimator for large-dimensional covariance
matrices," J. Multivariate Analysis 88(2), 2004 (here alpha is chosen by
validation NMSE instead of Ledoit-Wolf's analytic formula).

Hypothesis. HELPS: few calibration channels (small S), where sample
eigenvalues are noisy / the sample covariance is rank-deficient; shrinkage
pulls the spread of eigenvalues together. HURTS: large S and a nearly
low-rank true R, where the sample covariance is already accurate and the
shrinkage target (a flat spectrum) is far from the truth; also under a
channel-statistics mismatch it may not recover the lost directions.
"""
import numpy as np

from .baseline import build_estimator
from .metrics import nmse


def shrink_values(values, alpha):
    """Shrink eigenvalues toward their mean: (1-alpha)*lam + alpha*mean(lam).

    values (N,), alpha in [0, 1]. Returns a new array (input unchanged).
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    values = np.asarray(values, dtype=float)
    return (1.0 - alpha) * values + alpha * values.mean()


def select_alpha_rank(values, vectors, noise_var, Zval, Hval, rank_grid, alpha_grid):
    """Grid-search (alpha, rank) minimising validation NMSE.

    Returns (alpha, rank, best_score). Ties go to smaller alpha then rank.
    Number of validation candidates = len(alpha_grid) * len(rank_grid).
    """
    best_key = None
    for a in alpha_grid:
        v = shrink_values(values, a)
        for r in sorted(set(int(r) for r in rank_grid)):
            est = build_estimator(v, vectors, noise_var, r)
            key = (nmse(est.apply(Zval), Hval), a, r)
            if best_key is None or key < best_key:
                best_key = key
    score, alpha, rank = best_key
    return alpha, rank, score


def build_shrunk_estimator(values, vectors, noise_var, rank, alpha):
    """Rank-r estimator built from shrunk eigenvalues (see module docstring)."""
    return build_estimator(shrink_values(values, alpha), vectors, noise_var, rank)
