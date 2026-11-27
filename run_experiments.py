"""Data -> all methods -> metrics, tables and figures.

Usage (from the repository root):
    python run_experiments.py --config configs/smoke.json   # ~1 minute check
    python run_experiments.py --config configs/final.json   # full evaluation

Outputs go to  results/<config name>/  (created automatically):
    cases.csv      one row per (condition, replicate, method): NMSE, rank, tuned parameter
    summary.csv    mean NMSE and 95% bootstrap CI per (condition, method)
    paired.csv     paired per-replicate differences (reference - challenger)
    timing.csv     setup and per-block time (median over repeats, after warm-up)
    meta.json      config, seeds, library/hardware versions, wall-clock time
    fig_*.png      figures generated from the saved CSV files / saved arrays

Protocol (one *replicate* = one independent paired case):
    calibration  S clean channels (SIMULATION PRIVILEGE) -> sample covariance
    validation   V (truth, observation) pairs -> select rank (+ alpha / scale)
    test         Q (truth, observation) pairs -> final NMSE (truth never used
                 for any selection). Every method sees the same Z and the same
                 calibration set, so differences are paired within a replicate.
    Uncertainty is a percentile bootstrap over replicates (whole channel draws).
"""
import argparse
import csv
import json
import os
import platform
import sys
import time

import numpy as np

from src import baseline as B
from src import data as D
from src import modified as M
from src.metrics import bootstrap_mean_ci, nmse

METHODS = ["ls", "baseline", "modified", "modified_fullrank",
           "tuned_loading", "oracle_full", "oracle_lowrank"]
PAIRS = [("baseline", "modified"),             # primary comparison
         ("tuned_loading", "modified"),        # budget-matched control
         ("modified_fullrank", "modified")]    # ablation: remove rank reduction


# ----------------------------------------------------------------------------
def fit_and_estimate(rep, cfg, noise_var):
    """Fit every method on one replicate and return {method: info dict}.

    info: nmse (float), rank, param (alpha / noise scale / None),
          cands (number of validation candidates evaluated), est (test estimate).
    """
    N = cfg["N"]
    rg, ag, sg = cfg["rank_grid"], cfg["alpha_grid"], cfg["scale_grid"]
    Zt, Ht = rep["test_Z"], rep["test_H"]
    Zv, Hv = rep["val_Z"], rep["val_H"]
    vals, vecs = B.eig_desc(B.sample_covariance(rep["calib_H"]))
    out = {}

    def add(name, est, rank, param, cands):
        out[name] = dict(nmse=nmse(est, Ht), rank=rank, param=param, cands=cands, est=est)

    add("ls", B.ls_estimate(Zt), N, None, 0)

    r, _ = B.select_rank(vals, vecs, noise_var, Zv, Hv, rg)
    add("baseline", B.build_estimator(vals, vecs, noise_var, r).apply(Zt), r, None, len(rg))

    a, r, _ = M.select_alpha_rank(vals, vecs, noise_var, Zv, Hv, rg, ag)
    add("modified", M.build_shrunk_estimator(vals, vecs, noise_var, r, a).apply(Zt),
        r, a, len(rg) * len(ag))

    a, r, _ = M.select_alpha_rank(vals, vecs, noise_var, Zv, Hv, [N], ag)
    add("modified_fullrank", M.build_shrunk_estimator(vals, vecs, noise_var, r, a).apply(Zt),
        r, a, len(ag))

    r, s = B.select_rank_and_noise_scale(vals, vecs, noise_var, Zv, Hv, rg, sg)
    add("tuned_loading", B.build_estimator(vals, vecs, noise_var, r, noise_scale=s).apply(Zt),
        r, s, len(rg) * len(sg))

    # References: use the TRUE covariance of the test distribution (oracle).
    add("oracle_full", B.dense_lmmse(rep["R_test"], noise_var, Zt), N, None, 0)
    ov, ou = B.eig_desc(rep["R_test"])
    L = rep["L_test"]
    add("oracle_lowrank", B.build_estimator(ov, ou, noise_var, L).apply(Zt), L, None, 0)
    return out


def conditions(cfg):
    conds = []
    for nv in cfg["noise_vars"]:
        for S in cfg["calib_sizes"]:
            conds.append(dict(condition="nominal", noise_var=nv, S=S, test_model=None))
    st = cfg["stress"]
    for S in cfg["calib_sizes"]:
        conds.append(dict(condition="stress", noise_var=st["noise_var"], S=S,
                          test_model=st["test_model"]))
    return conds


def run_cases(cfg):
    rows = []
    for ci, c in enumerate(conditions(cfg)):
        for k in range(cfg["replicates"]):
            ss = np.random.SeedSequence([cfg["base_seed"], ci, k])
            rep = D.make_replicate(ss, cfg["N"], cfg["model"], c["S"], cfg["val_count"],
                                   cfg["test_count"], c["noise_var"], c["test_model"])
            res = fit_and_estimate(rep, cfg, c["noise_var"])
            for m in METHODS:
                r = res[m]
                assert np.isfinite(r["nmse"])
                rows.append(dict(condition=c["condition"], noise_var=c["noise_var"], S=c["S"],
                                 replicate=k, method=m, nmse=r["nmse"], rank=r["rank"],
                                 param="" if r["param"] is None else r["param"],
                                 val_candidates=r["cands"]))
    return rows


# ----------------------------------------------------------------------------
def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summarize(rows, cfg):
    rng = np.random.default_rng(cfg["base_seed"] + 1)
    groups = {}
    for r in rows:
        key = (r["condition"], float(r["noise_var"]), int(r["S"]))
        groups.setdefault(key, {}).setdefault(r["method"], {})[int(r["replicate"])] = r
    summary, paired = [], []
    for key, bym in groups.items():
        cond, nv, S = key
        for m, reps in bym.items():
            ks = sorted(reps)
            v = [float(reps[k]["nmse"]) for k in ks]
            mean, lo, hi = bootstrap_mean_ci(v, rng, cfg["n_boot"])
            summary.append(dict(condition=cond, noise_var=nv, S=S, method=m, n_rep=len(ks),
                                nmse_mean=mean, nmse_ci_lo=lo, nmse_ci_hi=hi,
                                rank_mean=np.mean([float(reps[k]["rank"]) for k in ks])))
        for ref, chal in PAIRS:
            ks = sorted(bym[ref])
            a = np.array([float(bym[ref][k]["nmse"]) for k in ks])
            b = np.array([float(bym[chal][k]["nmse"]) for k in ks])
            d, rel = a - b, (a - b) / a        # positive = challenger better
            dm, dlo, dhi = bootstrap_mean_ci(d, rng, cfg["n_boot"])
            rm, rlo, rhi = bootstrap_mean_ci(rel, rng, cfg["n_boot"])
            paired.append(dict(condition=cond, noise_var=nv, S=S, reference=ref,
                               challenger=chal, n_rep=len(ks), diff_mean=dm, diff_ci_lo=dlo,
                               diff_ci_hi=dhi, rel_mean=rm, rel_ci_lo=rlo, rel_ci_hi=rhi,
                               frac_challenger_better=float(np.mean(d > 0))))
    return summary, paired


# ----------------------------------------------------------------------------
def time_fn(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), float(np.percentile(ts, 25)), float(np.percentile(ts, 75))


def run_timing(cfg):
    """Setup (covariance + eigh/solve + estimator) vs per-block application time."""
    t = cfg["timing"]
    rows = []
    for N in t["sizes"]:
        paths = cfg["model"]["paths"]
        F, p, R = D.channel_model(N=N, **cfg["model"])
        rng = np.random.default_rng(0)
        Hc = D.draw_channels(rng, F, p, t["S"])
        Zt = D.draw_channels(rng, F, p, t["blocks"])
        nv, rank, alpha = 0.1, paths, 0.2

        def setup_base():
            v, u = B.eig_desc(B.sample_covariance(Hc))
            return B.build_estimator(v, u, nv, rank)

        def setup_mod():
            v, u = B.eig_desc(B.sample_covariance(Hc))
            return M.build_shrunk_estimator(v, u, nv, rank, alpha)

        def setup_dense():
            Rh = B.sample_covariance(Hc)
            return np.linalg.solve(Rh + nv * np.eye(N), Rh).conj().T

        eb, em, A = setup_base(), setup_mod(), setup_dense()
        items = [("baseline", setup_base, lambda: eb.apply(Zt)),
                 ("modified", setup_mod, lambda: em.apply(Zt)),
                 ("dense_lmmse", setup_dense, lambda: Zt @ A.T)]
        for name, su, ap in items:
            sm = time_fn(su, t["warmup"], t["repeats"])
            am = time_fn(ap, t["warmup"], t["repeats"])
            rows.append(dict(N=N, S=t["S"], rank=rank if name != "dense_lmmse" else N,
                             method=name, setup_s=sm[0], setup_q25=sm[1], setup_q75=sm[2],
                             per_block_us=am[0] / t["blocks"] * 1e6,
                             per_block_q25_us=am[1] / t["blocks"] * 1e6,
                             per_block_q75_us=am[2] / t["blocks"] * 1e6))
    return rows


# ----------------------------------------------------------------------------
COLORS = {"ls": "#7f7f7f", "baseline": "#0072B2", "modified": "#D55E00",
          "modified_fullrank": "#CC79A7", "tuned_loading": "#009E73",
          "oracle_full": "#000000", "oracle_lowrank": "#E69F00"}
LABELS = {"ls": "LS (unprocessed)", "baseline": "baseline (low-rank, sample cov.)",
          "modified": "modified (+ shrinkage)", "modified_fullrank": "ablation: shrinkage, no rank cut",
          "tuned_loading": "control: tuned diagonal loading",
          "oracle_full": "oracle full-rank (true R)", "oracle_lowrank": "oracle low-rank (true R)"}


def make_figures(out_dir, summary, paired, example):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nominal = [s for s in summary if s["condition"] == "nominal"]
    nvs = sorted({s["noise_var"] for s in nominal})
    Ss = sorted({s["S"] for s in summary})

    # 1. overall NMSE vs S, one panel per noise variance
    fig, axes = plt.subplots(1, len(nvs), figsize=(4.2 * len(nvs), 3.8), sharey=False, squeeze=False)
    for ax, nv in zip(axes[0], nvs):
        for j, m in enumerate(METHODS):
            xs, ys, lo, hi = [], [], [], []
            for i, S in enumerate(Ss):
                r = [s for s in nominal if s["noise_var"] == nv and s["S"] == S and s["method"] == m][0]
                xs.append(i + (j - 3) * 0.04)
                ys.append(r["nmse_mean"]); lo.append(r["nmse_mean"] - r["nmse_ci_lo"])
                hi.append(r["nmse_ci_hi"] - r["nmse_mean"])
            ax.errorbar(xs, ys, yerr=[lo, hi], color=COLORS[m], marker="o", ms=3.5, lw=1.2,
                        capsize=2, label=LABELS[m], ls="--" if m.startswith("oracle") else "-")
        ax.set_xticks(range(len(Ss)), [str(s) for s in Ss])
        ax.set_yscale("log")
        ax.set_xlabel("calibration channels S")
        ax.set_title(f"noise variance $\\sigma^2$={nv:g}")
        ax.grid(alpha=0.3, which="both")
    axes[0][0].set_ylabel("test NMSE (lower is better)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, frameon=False)
    fig.suptitle("Overall comparison (mean over replicates, 95% bootstrap CI)", fontsize=10)
    fig.tight_layout(rect=(0, 0.17, 1, 0.95))
    fig.savefig(os.path.join(out_dir, "fig_overall.png"), dpi=160)
    plt.close(fig)

    # 2. paired relative improvement per condition
    fig, ax = plt.subplots(figsize=(6.6, 0.38 * len(paired) / len(PAIRS) * 2 + 1.8))
    conds = []
    for p in paired:
        k = (p["condition"], p["noise_var"], p["S"])
        if k not in conds:
            conds.append(k)
    ypos = {k: i for i, k in enumerate(conds)}
    series = [("baseline", "modified", "vs baseline", "#D55E00", -0.12),
              ("tuned_loading", "modified", "vs tuned diagonal loading (same budget)", "#009E73", 0.12)]
    for ref, chal, lab, col, off in series:
        pts = [p for p in paired if p["reference"] == ref and p["challenger"] == chal]
        ax.errorbar([100 * p["rel_mean"] for p in pts],
                    [ypos[(p["condition"], p["noise_var"], p["S"])] + off for p in pts],
                    xerr=[[100 * (p["rel_mean"] - p["rel_ci_lo"]) for p in pts],
                          [100 * (p["rel_ci_hi"] - p["rel_mean"]) for p in pts]],
                    fmt="o", ms=4, color=col, capsize=2, label=lab)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(conds)), [f"{c[0]}  $\\sigma^2$={c[1]:g}  S={c[2]}" for c in conds], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("paired NMSE reduction of modified method (%)  [>0: modified better]")
    ax.set_title("Per-replicate paired relative difference, 95% bootstrap CI", fontsize=10)
    ax.set_xlim(-5, 80)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_paired.png"), dpi=160)
    plt.close(fig)

    # 3. stress vs nominal at the stress noise level
    st_nv = [s for s in summary if s["condition"] == "stress"][0]["noise_var"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True)
    show = ["ls", "baseline", "modified", "oracle_lowrank"]
    for ax, cond in zip(axes, ["nominal", "stress"]):
        w = 0.8 / len(show)
        for j, m in enumerate(show):
            vals, lo, hi = [], [], []
            for S in Ss:
                r = [s for s in summary if s["condition"] == cond and s["noise_var"] == st_nv
                     and s["S"] == S and s["method"] == m][0]
                vals.append(r["nmse_mean"]); lo.append(r["nmse_mean"] - r["nmse_ci_lo"])
                hi.append(r["nmse_ci_hi"] - r["nmse_mean"])
            ax.bar(np.arange(len(Ss)) + (j - 1.5) * w, vals, w, yerr=[lo, hi], color=COLORS[m],
                   label=LABELS[m], capsize=2)
        ax.set_yscale("log")
        ax.set_xticks(range(len(Ss)), [str(s) for s in Ss])
        ax.set_xlabel("calibration channels S")
        ax.set_title("nominal test channels" if cond == "nominal" else "STRESS: changed delay/power profile",
                     fontsize=9)
        ax.grid(alpha=0.3, axis="y", which="both")
    axes[0].set_ylabel(f"test NMSE ($\\sigma^2$={st_nv:g}, lower is better)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(out_dir, "fig_stress.png"), dpi=160)
    plt.close(fig)

    # 4. representative example (one test channel)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    k = np.arange(len(example["truth"]))
    ax.plot(k, example["truth"], color="k", lw=2, label="true channel")
    ax.plot(k, example["ls"], color=COLORS["ls"], lw=0.9, label="LS observation")
    ax.plot(k, example["baseline"], color=COLORS["baseline"], lw=1.2,
            label=f"baseline (rank {example['rank_b']})")
    ax.plot(k, example["modified"], color=COLORS["modified"], lw=1.2, ls="--",
            label=f"modified (rank {example['rank_m']}, $\\alpha$={example['alpha']:g})")
    ax.set_xlabel("subcarrier index k")
    ax.set_ylabel("channel magnitude |h[k]| (unitless)")
    ax.set_title(example["title"], fontsize=9)
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_example.png"), dpi=160)
    plt.close(fig)


def representative_example(cfg):
    S, nv = min(cfg["calib_sizes"]), 0.1
    ss = np.random.SeedSequence([cfg["base_seed"], 999, 0])
    rep = D.make_replicate(ss, cfg["N"], cfg["model"], S, cfg["val_count"], cfg["test_count"], nv)
    res = fit_and_estimate(rep, cfg, nv)
    return dict(truth=np.abs(rep["test_H"][0]), ls=np.abs(res["ls"]["est"][0]),
                baseline=np.abs(res["baseline"]["est"][0]),
                modified=np.abs(res["modified"]["est"][0]),
                rank_b=res["baseline"]["rank"], rank_m=res["modified"]["rank"],
                alpha=res["modified"]["param"],
                title=f"One test channel, S={S} calibration channels, $\\sigma^2$={nv:g} "
                      f"(seed [{cfg['base_seed']}, 999, 0])")


# ----------------------------------------------------------------------------
def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="path to a JSON config, e.g. configs/smoke.json")
    ap.add_argument("--out", default="results", help="parent output directory (default: results)")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)
    out_dir = os.path.join(args.out, cfg["name"])
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.perf_counter()
    rows = run_cases(cfg)
    fields = ["condition", "noise_var", "S", "replicate", "method", "nmse", "rank", "param",
              "val_candidates"]
    write_csv(os.path.join(out_dir, "cases.csv"), rows, fields)
    t_cases = time.perf_counter() - t0

    rows = read_csv(os.path.join(out_dir, "cases.csv"))      # figures/tables come from saved data
    summary, paired = summarize(rows, cfg)
    write_csv(os.path.join(out_dir, "summary.csv"), summary, list(summary[0]))
    write_csv(os.path.join(out_dir, "paired.csv"), paired, list(paired[0]))

    timing = run_timing(cfg)
    write_csv(os.path.join(out_dir, "timing.csv"), timing, list(timing[0]))

    make_figures(out_dir, summary, paired, representative_example(cfg))

    import matplotlib
    meta = dict(config=cfg, command=" ".join(sys.argv), python=sys.version.split()[0],
                numpy=np.__version__, matplotlib=matplotlib.__version__,
                platform=platform.platform(), cpu=cpu_name(), cpu_count=os.cpu_count(),
                seconds_cases=round(t_cases, 1),
                seconds_total=round(time.perf_counter() - t0, 1),
                note="SYNTHETIC data only; calibration uses clean channels (declared simulation privilege).")
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # console digest
    print(f"wrote {out_dir}/  ({meta['seconds_total']} s total)")
    print("paired NMSE reduction of modified vs baseline (mean, 95% CI, % of replicates better):")
    for p in paired:
        if p["reference"] == "baseline":
            print(f"  {p['condition']:7s} sigma2={p['noise_var']:<5g} S={p['S']:<4d} "
                  f"{100*p['rel_mean']:6.1f}%  [{100*p['rel_ci_lo']:6.1f}, {100*p['rel_ci_hi']:6.1f}]  "
                  f"better in {100*p['frac_challenger_better']:.0f}%")


if __name__ == "__main__":
    main()
