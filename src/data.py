"""Synthetic OFDM channel generator (SYNTHETIC data only; no real measurements).

Notation (all complex arrays; rows are independent channel blocks):
    N        number of subcarriers
    L        number of delayed paths
    F        (N, L)  Fourier matrix, F[k, l] = exp(-2j*pi*k*d_l/N)
    power    (L,)    mean power p_l of each path, sums to 1
    R_true   (N, N)  true channel covariance  F diag(p) F^H
    H        (count, N) channel draws, one block per row (h = F a)
    Z        (count, N) least-squares observations z = h + w (unit pilots)

Splitting rule: every replicate owns three independent random streams
(calibration, validation, test) spawned from one SeedSequence, so the three
sets are different channel realizations and the test truth is never seen by
any estimator or by tuning.
"""
import numpy as np


def channel_model(N=64, paths=8, first_delay=0.25, spacing=1.0, decay=2.0):
    """Return (F, power, R_true) for an exponential power-delay profile.

    Delays are first_delay + spacing*l (in samples, fractional on purpose).
    power[l] is proportional to exp(-l/decay) and normalised to sum to 1.
    Defaults reproduce the track guide's channel_model().
    """
    delays = first_delay + spacing * np.arange(paths)
    power = np.exp(-np.arange(paths) / decay)
    power = power / power.sum()
    F = np.exp(-2j * np.pi * np.arange(N)[:, None] * delays[None, :] / N)
    R_true = (F * power[None, :]) @ F.conj().T
    return F, power, R_true


def draw_channels(rng, F, power, count):
    """Draw `count` channel blocks, shape (count, N).

    Path coefficients are circular complex Gaussian with E|a_l|^2 = power[l]
    (real and imaginary parts each have variance power[l]/2).
    """
    L = len(power)
    a = np.sqrt(power / 2.0) * (
        rng.normal(size=(count, L)) + 1j * rng.normal(size=(count, L))
    )
    return a @ F.T


def complex_noise(rng, shape, noise_var):
    """Circular complex Gaussian noise with E|w|^2 = noise_var."""
    return np.sqrt(noise_var / 2.0) * (
        rng.normal(size=shape) + 1j * rng.normal(size=shape)
    )


def make_replicate(seed_seq, N, model, S, V, Q, noise_var, test_model=None):
    """Create one independent replicate (calibration / validation / test).

    Parameters
    ----------
    seed_seq   : np.random.SeedSequence for this replicate
    N, model   : subcarriers and dict of channel_model kwargs (nominal model)
    S, V, Q    : number of calibration, validation and test channels
    noise_var  : sigma^2 of the LS-estimate noise (known to the estimators)
    test_model : optional dict of channel_model kwargs for a *different*
                 test distribution (stress case); calibration and
                 validation always use the nominal model.

    Returns a dict with keys
        calib_H (S, N)    clean calibration channels (simulation privilege)
        val_H, val_Z (V, N)   validation truth and observations
        test_H, test_Z (Q, N) test truth and observations
        R_nominal, R_test (N, N)  true covariances (references only)
        L_test            number of paths in the test model
    """
    s_cal, s_val, s_test, s_nv, s_nt = seed_seq.spawn(5)
    F, power, R_nom = channel_model(N=N, **model)
    tmodel = model if test_model is None else test_model
    Ft, pt, R_test = channel_model(N=N, **tmodel)

    calib_H = draw_channels(np.random.default_rng(s_cal), F, power, S)
    val_H = draw_channels(np.random.default_rng(s_val), F, power, V)
    test_H = draw_channels(np.random.default_rng(s_test), Ft, pt, Q)
    val_Z = val_H + complex_noise(np.random.default_rng(s_nv), val_H.shape, noise_var)
    test_Z = test_H + complex_noise(np.random.default_rng(s_nt), test_H.shape, noise_var)
    return dict(calib_H=calib_H, val_H=val_H, val_Z=val_Z, test_H=test_H,
                test_Z=test_Z, R_nominal=R_nom, R_test=R_test, L_test=len(pt))
