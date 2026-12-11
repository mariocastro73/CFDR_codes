"""Constant-force design comparison and force-calibration error (full n(t) observed).

Two studies, each with 20 synthetic datasets of 180 trajectories (true parameters
cfdr.ramp_inference.TRUE, N = n0 = 5 fixed), fitted with two adaptive Metropolis chains:
  design: which constant forces identify which parameters (low 0-10 pN, high 15-60 pN, all);
  scale:  data generated at s x nominal force (s = 0.8, 0.9, 1.1, 1.25, all 9 forces)
          but analysed with the nominal force, i.e. a force-calibration error.
Constant-force analogue of the ramp study of scripts/11_ramp_recovery.py.

Usage:
    OMP_NUM_THREADS=1 uv run python scripts/10_constant_force_designs.py [--n-reps 20]
        [--n-iter 30000] [--n-procs 20] [--quick]
Runtime: --quick (2 replicates, 2000 iterations) ~5 s on 6 processes; the default run
(140 fits x 2 chains x 30000 iterations) is estimated from that at ~5-10 min on 20.

Outputs (results/10_constant_force_designs/):
    replicates.csv  one row per study x design/scale x replicate x parameter: posterior q05,
                    median, q95, sd, rhat and true value
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr.paths import results_dir
from cfdr.ramp import PN, concat, simulate_ramp
from cfdr.ramp_inference import FORCES, KBT, N0, TRUE, UNITS, N, amh, prior_draw, rhat, to_phys

DESIGNS = {
    "low (0-10 pN)": [0, 2, 5, 10],
    "high (15-60 pN)": [15, 20, 30, 40, 60],
    "all (0-60 pN)": FORCES,
}
SCALES = [0.8, 0.9, 1.1, 1.25]
N_REPS, N_ITER, N_PROCS = 20, 30000, 20
QUICK_REPS, QUICK_ITER = 2, 2000


def make_const(forces, rng, s=1.0):
    """180 trajectories split over the forces, generated at s * F, reported at nominal F."""
    n_each = 180 // len(forces)
    parts = []
    for F in forces:
        parts.append(
            simulate_ramp(
                0.0, F * s, n_each, N, N0, TRUE, KBT, 200.0, rng, Ffun=lambda t, F=F: F * s + 0 * t
            )
        )
    D = concat(parts)
    D["Fs"] = D["Fs"] / s
    D["Fe"] = D["Fe"] / s
    return D


def job(a):
    kind, key, rep, n_iter = a
    # The seed depends only on rep: the design label never enters it.
    rng = np.random.default_rng(777 + rep)
    D = make_const(DESIGNS[key], rng) if kind == "design" else make_const(FORCES, rng, s=key)
    chs = []
    for c in range(2):
        ch, ar = amh(
            D,
            np.random.default_rng(rep * 7 + c + 5),
            n_iter,
            prior_draw(np.random.default_rng(rep * 13 + c)),
        )
        chs.append(to_phys(ch))
    x = np.vstack(chs)
    lo, med, hi = np.percentile(x, [5, 50, 95], 0)
    rh = rhat(chs)
    sd = x.std(0)  # whole-array reduction, as the original (column-wise differs by 1 ulp)
    return [
        dict(
            study=kind,
            design=key if kind == "design" else "all (0-60 pN)",
            force_scale=1.0 if kind == "design" else key,
            rep=rep,
            parameter=k,
            unit=UNITS[k],
            true=TRUE[k],
            q05=lo[j],
            median=med[j],
            q95=hi[j],
            sd=sd[j],
            rhat=rh[j],
        )
        for j, k in enumerate(PN)
    ]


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

    jobs = [("design", k, r, n_iter) for k in DESIGNS for r in range(n_reps)]
    jobs += [("scale", s, r, n_iter) for s in SCALES for r in range(n_reps)]
    with Pool(a.n_procs) as pool:
        out = pool.map(job, jobs, chunksize=1)
    df = pd.DataFrame([row for rows in out for row in rows])
    df.to_csv(out_dir / "replicates.csv", index=False)

    df["covered"] = (df["q05"] <= df["true"]) & (df["true"] <= df["q95"])
    df["converged"] = (
        df.groupby(["study", "design", "force_scale", "rep"])["rhat"].transform("max") < 1.1
    )
    tab = df.groupby(["study", "design", "force_scale", "parameter"], sort=False).agg(
        median=("median", "median"),
        sd=("sd", "median"),
        cov90=("covered", "mean"),
        converged=("converged", "mean"),
    )
    with pd.option_context("display.width", 120, "display.max_rows", 200):
        print(tab.round(4))
    print(f"\nwrote {out_dir}/replicates.csv ({len(out)} fits)")


if __name__ == "__main__":
    main()
