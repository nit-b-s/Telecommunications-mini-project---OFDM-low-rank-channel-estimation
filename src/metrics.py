"""Evaluation metrics and paired-uncertainty helpers."""
import numpy as np


def nmse(H_hat, H):
    """Normalised MSE = sum ||h_hat - h||^2 / sum ||h||^2 over all rows.

    H_hat, H : (Q, N) complex. Returns a float; SMALLER is better.
    Total error divided by total channel energy (as in the track guide).
    """
    H_hat = np.asarray(H_hat)
    H = np.asarray(H)
    if H_hat.shape != H.shape:
        raise ValueError(f"shape mismatch {H_hat.shape} vs {H.shape}")
    return float(np.sum(np.abs(H_hat - H) ** 2) / np.sum(np.abs(H) ** 2))


def bootstrap_mean_ci(values, rng, n_boot=2000, level=0.95):
    """Mean and percentile-bootstrap CI over independent replicates.

    `values` holds ONE number per independent replicate (whole channel
    draws are the resampling unit, never individual subcarriers/samples).
    Returns (mean, lo, hi).
    """
    v = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    a = (1.0 - level) / 2.0
    return float(v.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))
