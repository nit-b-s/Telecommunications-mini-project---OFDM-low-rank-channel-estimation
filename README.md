# Low-rank LMMSE OFDM channel estimation + covariance shrinkage

EEP55C36 Computational Methods final project, **Track T (Telecommunications)**.
Paper: O. Edfors, M. Sandell, J.-J. van de Beek, S. K. Wilson, P. O. Börjesson,
"OFDM Channel Estimation by Singular Value Decomposition," *IEEE Trans. Commun.* 46(7), 931-939, 1998,
[doi:10.1109/26.701321](https://doi.org/10.1109/26.701321).
Technical report: [`report/report.pdf`](report/report.pdf) (LaTeX source in [`report/`](report/)).

**Reproduced:** low-rank LMMSE estimation of one OFDM block from least-squares (LS) pilot estimates with
unit-magnitude pilots, using an eigen-decomposition of the channel covariance (guide pages 1-3).
**Out of scope:** synchronisation, sparse pilots, the paper's full modulation/BER experiments, real measurements.
All data are **synthetic**.

**What changed (one change):** the covariance used by the estimator is the sample covariance of `S` clean calibration
channels. The modification shrinks its eigenvalues toward their mean, `lam' = (1-alpha) lam + alpha mean(lam)`
([`src/modified.py`](src/modified.py)); `alpha` (and the rank) are chosen on validation data. `alpha = 0` is exactly the baseline.

## Where things are
| What | Where |
|---|---|
| Baseline (low-rank LMMSE, rank selection) | [`src/baseline.py`](src/baseline.py) |
| Modification (eigenvalue shrinkage, alpha selection) | [`src/modified.py`](src/modified.py) |
| Synthetic channel generator, splits, seeds | [`src/data.py`](src/data.py) |
| NMSE and bootstrap CI | [`src/metrics.py`](src/metrics.py) |
| Local checks | [`tests/test_checks.py`](tests/test_checks.py) |
| Experiment runner / configs | [`run_experiments.py`](run_experiments.py), [`configs/`](configs/) |
| Submitted results | [`results/final/`](results/final/) |
| Technical report (PDF + LaTeX source) | [`report/`](report/) |
| Decisions / commit plan | [`docs/progress.md`](docs/progress.md) |

## Method in brief
Per block, `N` subcarriers: `z = h + w`, `E[h h^H] = R`, `E[w w^H] = sigma^2 I`. LMMSE minimises
`E||h - A z||^2` giving `A = R (R + sigma^2 I)^-1`. With `R = U diag(lam) U^H`, the rank-`r` estimator is
`h_hat = U_r diag(lam_j/(lam_j+sigma^2)) U_r^H z`. Setup (covariance + eigh) is O(N^3) and reusable while statistics
stay fixed; applying it costs O(N r) per block. Code uses row convention, `H_hat = ((Z @ conj(U)) * gains) @ U.T`.
Assumption that can fail: the channel is zero-mean with covariance fixed between calibration and use (stress case changes it).
Optimisation objective (MSE) is distinct from task quality (reported as NMSE = total error / total channel energy, **lower is better**).

## Setup and quick start
Commands are shown for **Windows PowerShell** and for **Linux/macOS**; steps 1 and 3 are identical on both (`dir` becomes `ls`). Type one line at a time and wait for the prompt to
return. Run everything from the **repository folder** (the one that contains `run_experiments.py`).

**1. Get the code and enter the folder**
```powershell
git clone https://github.com/nit-b-s/Telecommunications-mini-project---OFDM-low-rank-channel-estimation
cd Telecommunications-mini-project---OFDM-low-rank-channel-estimation
git checkout v1.0-submission
dir                                   # macOS/Linux: ls
```
`git checkout` prints a harmless "detached HEAD" notice. `dir` should list `README.md`, `requirements.txt`, `run_experiments.py` and the
folders `src`, `tests`, `configs` and `results`. If `run_experiments.py` is missing, `cd` into the folder that contains it.

**2. Create and activate a virtual environment, then install the requirements**

Windows (PowerShell):
```powershell
python --version                      # Python 3 is needed (tested with 3.13)
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
Linux / macOS (terminal):
```bash
python3 --version                     # Python 3 is needed (tested with 3.13)
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
The prompt then starts with `(.venv)`. `source .venv/bin/activate` only works on Linux/macOS, not in PowerShell. If PowerShell says
*running scripts is disabled*, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and activate again. On Windows, if `python`
is not recognised, use `py` instead. On Linux, if `venv` is missing, install it first (Debian/Ubuntu: `sudo apt install python3-venv`).

**3. Run the checks, the smoke test and the full evaluation**
```powershell
python -m unittest discover -s tests -v
python run_experiments.py --config configs/smoke.json
python run_experiments.py --config configs/final.json
```
Expected: the checks end with `Ran 19 tests` and `OK`; each run prints a line beginning `wrote results` and a short table of the paired
NMSE reduction of the modified method versus the baseline (positive means the modified method is better).

**4. Look at the outputs**

Windows (PowerShell):
```powershell
dir results\final
start results\final\fig_overall.png
```
Linux / macOS (terminal):
```bash
ls results/final
xdg-open results/final/fig_overall.png     # macOS: open results/final/fig_overall.png
```

**Tested on:** Linux x86_64, Python 3.13, numpy 2.5.3, matplotlib 3.11.2 (full runs); the 19 local checks were also run on Windows
(PowerShell). The submitted version is the Git tag `v1.0-submission` (its full commit hash is given in the course submission).

| Command | Purpose | Time (2-core Xeon 2.1 GHz, Linux) | Output |
|---|---|---|---|
| `python -m unittest discover -s tests -v` | 19 local checks | < 1 s | "OK" |
| `python run_experiments.py --config configs/smoke.json` | quick run, both methods | ~2 s | `results/smoke/` |
| `python run_experiments.py --config configs/final.json` | full evaluation | ~12 s | `results/final/` |

Each run writes `cases.csv`, `summary.csv`, `paired.csv`, `timing.csv`, `meta.json` (config, seeds, versions, hardware) and
`fig_overall.png`, `fig_paired.png`, `fig_stress.png`, `fig_example.png`. Figures are generated from the saved CSVs (the
example figure is regenerated from its documented seed). Directories are created automatically. Results are deterministic
given the seeds (up to last-digit floating-point differences across BLAS builds); only timings vary by machine.

## Protocol
- **Replicate** = one independent paired case with its own calibration (S clean channels, *simulation privilege, declared*),
  validation (50), and test (500) channel draws from three separate random streams (`SeedSequence([base_seed, condition, replicate])`).
  Estimators know `sigma^2`; no method sees clean test channels.
- **Settings:** `S` in {8, 32, 128} x `sigma^2` in {0.01, 0.1, 1}, `N = 64`, 8 paths, 50 replicates each; plus a **stress** case
  (calibration/validation from the nominal profile, test from 10 paths, delays 0.6 + 1.3l, slower decay) at `sigma^2 = 0.1`.
- **Methods:** LS; baseline (rank tuned on validation); **modified** (alpha and rank tuned); ablation `modified_fullrank`
  (shrinkage without rank reduction; switching shrinkage off = baseline); budget-matched control `tuned_loading` (rank + a
  multiplier on `sigma^2`, same grid size); oracle full-rank and low-rank with the *true* test covariance (references only).
- **Primary metric:** test NMSE per replicate. **Uncertainty:** percentile bootstrap (2000) over replicates (whole channel
  draws, never single subcarriers). Paired differences are per replicate: (baseline - modified)/baseline.
- **Validation budgets:** baseline evaluates 12 candidates (ranks); modified evaluates 72 (6 alphas x 12 ranks), so it has more
  tuning freedom; the `tuned_loading` control (72 candidates) is included to check that the gain is not just extra tuning.
- **Timing:** median of 20 repeats after 3 warm-ups, 1000 blocks, `S = 32`, fixed rank 8; setup (covariance + eigh/solve) and
  per-block apply reported separately (`timing.csv`).

## Main results (`results/final`, 50 replicates per setting)
Mean test NMSE (lower is better), `sigma^2 = 0.1`:

| S | LS | baseline | modified | oracle (true R) |
|---|---|---|---|---|
| 8 | 0.0998 | 0.0405 | 0.0137 | 0.0120 |
| 32 | 0.0999 | 0.0123 | 0.0123 | 0.0121 |
| 128 | 0.1001 | 0.0121 | 0.0121 | 0.0120 |

- **Helps** at `S = 8`: paired NMSE reduction vs baseline 61% (95% CI 56-65%) at `sigma^2 = 0.1`, 63% at 0.01, 14% at 1; better in 100% of replicates.
  It also beats the budget-matched `tuned_loading` control there (47% at `sigma^2 = 0.1`; only 2%, CI [0.0, 3.9], at `sigma^2 = 1`).
- **No gain or tiny loss** at `S = 32, 128`: differences are within about +/-0.3%; at `S = 128` the modified method is slightly worse in most
  replicates (CI excludes zero, magnitude ~0.05%), consistent with the validation-tuned alpha adding selection noise when the sample covariance is already accurate.
  At `S = 32` it is slightly worse than the `tuned_loading` control (-0.1 to -0.9%).
- **Ablation:** at `S = 8`, `sigma^2 = 0.1`, shrinkage without the rank cut gives NMSE 0.0355, the baseline 0.0405 and the full method
  0.0137, so both parts are needed.
- **Stress case:** both methods are far from the oracle (about 0.16 vs 0.015) and worse than plain LS (about 0.10) because calibration never saw the new delays; shrinkage
  helps only at `S = 8` (19.5%) and does not repair the mismatch. Do not claim robustness from this method.
- **Cost:** setup time of baseline and modified is the same within noise (one `eigh`; shrinkage only edits eigenvalues). Per-block apply at `N = 256`:
  about 0.8 us (rank 8) vs about 6 us (dense LMMSE); timings depend on the machine.
- Interpretation (not proven here): with `S = 8` calibration channels from an 8-path model, the sample covariance spans the true signal subspace
  almost surely, so the gain presumably comes from noisy eigenvalue estimates rather than wrong directions.

## Limitations
Synthetic Gaussian channel with known `sigma^2`; clean calibration channels (privilege); chosen alpha hits the grid maximum 0.7 in 76% of
`S = 8` replicates, so the best alpha may exceed the grid; the control's tuning grid is one design among many; timings come from a small shared 2-core VM.

## Citations and assistance declaration
- Edfors et al. 1998 (above). Shrinkage idea: O. Ledoit and M. Wolf, "A well-conditioned estimator for large-dimensional covariance
  matrices," *J. Multivariate Analysis* 88(2), 365-411, 2004 (here alpha is chosen by validation, not by their formula).
- Only NumPy/Matplotlib are used; no external channel-estimation code. No data other than the generator in `src/data.py`.
- AI assistance statement: Some parts of the code, tests, and configs were written with help from Claude Code. However, I took time to understand each piece of code and its implementation in detail. I also took its help in the steps to follow to create this project. I selected this project to further my understanding of the telecommunications field and OFDM and its implementation, even though the other project choices would probably have been easier for me.
