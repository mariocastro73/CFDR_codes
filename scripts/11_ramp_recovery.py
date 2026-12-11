"""Parameter recovery from force-ramp vs constant-force vs mixed designs (full n(t) observed).

For each replicate one dataset per design is simulated with the true parameters
(cfdr.ramp_inference.TRUE, N = n0 = 5 fixed) and fitted with two adaptive Metropolis chains;
the three designs of a replicate share the dataset seed. Shows which parameters a ramp
identifies better than constant forces (ramp-vs-constant comparison of the SM).

Usage:
    OMP_NUM_THREADS=1 uv run python scripts/11_ramp_recovery.py [--n-reps 20] [--n-iter 30000]
        [--n-procs 20] [--quick]
Runtime: --quick (2 replicates, 2000 iterations) ~3 s on 6 processes; the default run
(60 fits x 2 chains x 30000 iterations) is estimated from that at a few minutes on 20.

Outputs (results/11_ramp_recovery/):
    replicates.csv  one row per design x replicate x parameter: posterior q05, median, q95,
                    mean, sd, rhat, true value, acceptance rate, n_traj, n_intervals and two
                    posterior correlations of the replicate
    coverage.csv    per design x subset (all / converged = max rhat < 1.1) x parameter:
                    number of replicates, 90% CI coverage, median of medians, mean and
                    median posterior sd, relative sd
"""

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr.paths import results_dir
from cfdr.ramp import PN
from cfdr.ramp_inference import DESIGNS, TRUE, UNITS, fit_replicate

N_REPS, N_ITER, N_PROCS = 20, 30000, 20
QUICK_REPS, QUICK_ITER = 2, 2000


def replicate_rows(out):
    rows = []
    for o in out:
        for j, k in enumerate(PN):
            rows.append(
                dict(
                    design=o["design"],
                    rep=o["rep"],
                    parameter=k,
                    unit=UNITS[k],
                    true=TRUE[k],
                    q05=o["lo"][j],
                    median=o["med"][j],
                    q95=o["hi"][j],
                    mean=o["mean"][j],
                    sd=o["sd"][j],
                    rhat=o["rhat"][j],
                    max_rhat=max(o["rhat"]),
                    acceptance=o["acc"],
                    n_traj=o["n_traj"],
                    n_intervals=o["n_int"],
                    corr_kon0_dx_on=o["corr_kon_dxon"],
                    corr_koff0_dx_off=o["corr_koff_dxoff"],
                )
            )
    return pd.DataFrame(rows)


def coverage_rows(out, truth):
    rows = []
    for d in DESIGNS:
        R = [o for o in out if o["design"] == d]
        for subset, sel in (("all", R), ("converged", [o for o in R if max(o["rhat"]) < 1.1])):
            if not sel:
                continue
            lo, hi, med, sd = (np.array([o[k] for o in sel]) for k in ("lo", "hi", "med", "sd"))
            cov = ((lo <= truth) & (truth <= hi)).mean(0)
            for j, k in enumerate(PN):
                rows.append(
                    dict(
                        design=d,
                        subset=subset,
                        parameter=k,
                        unit=UNITS[k],
                        true=truth[j],
                        n_reps=len(sel),
                        coverage90=cov[j],
                        median_of_medians=np.median(med[:, j]),
                        mean_sd=sd[:, j].mean(),
                        median_sd=np.median(sd[:, j]),
                        rel_sd=sd[:, j].mean() / max(np.median(med[:, j]), 1e-9),
                    )
                )
    return pd.DataFrame(rows)


def print_tables(out, truth):
    for d in DESIGNS:
        R = [o for o in out if o["design"] == d]
        lo, hi, med, sd = (np.array([o[k] for o in R]) for k in ("lo", "hi", "med", "sd"))
        cov = ((lo <= truth) & (truth <= hi)).mean(0)
        print(
            f"\n== {d}: n_traj={R[0]['n_traj']} | max Rhat={np.max([o['rhat'] for o in R]):.3f}"
            f" | acc={np.mean([o['acc'] for o in R]):.2f}"
        )
        print("param      truth   median_of_med  mean_sd  rel_sd   cov90")
        for j, nm in enumerate(PN):
            rel = sd[:, j].mean() / max(np.median(med[:, j]), 1e-9)
            print(
                f"{nm:8s} {truth[j]:7.3f} {np.median(med[:, j]):10.3f} {sd[:, j].mean():9.3f}"
                f" {rel:7.2f} {cov[j]:7.2f}"
            )
        print(
            f"corr(kon0,dx_on) mean={np.mean([o['corr_kon_dxon'] for o in R]):.2f}"
            f"  corr(koff0,dx_off) mean={np.mean([o['corr_koff_dxoff'] for o in R]):.2f}"
        )
        conv = [o for o in R if max(o["rhat"]) < 1.1]
        print(f"{d}: converged {len(conv)}/{len(R)} (Rhat<1.1)")
        if not conv:
            continue
        lo, hi, med, sd = (np.array([o[k] for o in conv]) for k in ("lo", "hi", "med", "sd"))
        cov = ((lo <= truth) & (truth <= hi)).mean(0)
        print("param   median_sd  cov90 (converged only)")
        for j, nm in enumerate(PN):
            print(f"{nm:8s} {np.median(sd[:, j]):8.4f} {cov[j]:6.2f}")
        print(
            "lambda0 lo5 median",
            np.median(lo[:, 4]).round(5),
            " frac lo<0.005:",
            (lo[:, 4] < 0.005).mean().round(2),
        )
        print(
            "kon0 median",
            np.median(med[:, 2]).round(4),
            " z-bias",
            np.median((med[:, 2] - 0.02) / sd[:, 2]).round(2),
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--n-reps", type=int, default=None, help=f"replicates ({N_REPS})")
    ap.add_argument("--n-iter", type=int, default=None, help=f"iterations per chain ({N_ITER})")
    ap.add_argument("--n-procs", type=int, default=N_PROCS, help=f"pool size ({N_PROCS})")
    ap.add_argument("--quick", action="store_true", help=f"{QUICK_REPS} reps, {QUICK_ITER} iter")
    a = ap.parse_args()
    n_reps = a.n_reps or (QUICK_REPS if a.quick else N_REPS)
    n_iter = a.n_iter or (QUICK_ITER if a.quick else N_ITER)
    out_dir = results_dir(Path(__file__).stem)

    jobs = [(d, r, n_iter) for r in range(n_reps) for d in DESIGNS]
    t0 = time.time()
    with Pool(a.n_procs) as pool:
        out = pool.map(fit_replicate, jobs, chunksize=1)
    truth = np.array([TRUE[k] for k in PN])
    replicate_rows(out).to_csv(out_dir / "replicates.csv", index=False)
    coverage_rows(out, truth).to_csv(out_dir / "coverage.csv", index=False)
    print(f"elapsed {time.time() - t0:.0f}s, reps={n_reps}, iters/chain={n_iter} (half kept)")
    print_tables(out, truth)
    print(f"\nwrote {out_dir}/replicates.csv, coverage.csv")


if __name__ == "__main__":
    main()
