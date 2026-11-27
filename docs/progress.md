# Progress log

Keep this file honest: add entries as you actually work, with real dates.
Suggested commit sequence (commit each stage yourself, in this order, so the
history shows real development; do not backdate):

1. `Plan: Track T scope, metric (NMSE, lower is better), protocol`  (this file + README skeleton)
2. `Baseline: low-rank LMMSE via eigh, data generator, NMSE`  (`src/baseline.py`, `src/data.py`, `src/metrics.py`)
3. `Verification: hand example, limits, shapes, no-mutation checks`  (`tests/`)  -- *tag or note this commit as the preserved working baseline*
4. `Modification: eigenvalue shrinkage toward mean of the sample covariance`  (`src/modified.py`)
5. `Experiments: runner, configs, CSV/figure outputs`  (`run_experiments.py`, `configs/`)
6. `Results + report + README`  (`results/final/`, `report/`)
7. Tag `v1.0-submission` and record the full hash: `git rev-parse v1.0-submission`

## Decisions
- Primary metric fixed in advance: test NMSE (sum of squared error / sum of channel energy), smaller is better.
- Calibration uses clean channels (simulation privilege, declared). Estimators know sigma^2.
- Modification = linear shrinkage of the sample-covariance eigenvalues toward their mean (`src/modified.py`); alpha = 0 is exactly the baseline.
- Added a budget-matched control (`tuned_loading`: tune a multiplier on sigma^2 plus rank, same number of validation candidates) because the modification tunes two parameters and the baseline only one.
- Ablations: shrinkage without rank reduction (`modified_fullrank`); switching shrinkage off = baseline.

## Open items / to do yourself
- [ ] Create the GitHub repository, grant access to the teaching team, submit the URL.
- [ ] Write the 2-3 page report (source in `report/`).
- [ ] Fill in the assistance declaration in the README with what you actually did vs. what was AI-generated.
- [ ] Re-run `python run_experiments.py --config configs/final.json` on your own machine and update the stated hardware/runtime.
- [ ] Be able to explain every function (interview): trace the equations on page 2 of the guide to `build_estimator`.
