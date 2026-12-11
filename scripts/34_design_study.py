"""MD experimental-design study: which equal-time design identifies lambda(F) of CFDR?

Each replicate simulates continuous-time n(t) at constant force for one design (A-E, see
cfdr.design) with a total MD time budget, fits the 7 CFDR parameters with an adaptive
Metropolis sampler on the sufficient-statistics likelihood (N = 6 known, MD-scale prior with
lambda2 <= 0.05 1/pN) and stores posterior quantiles. Truth: cfdr.design.BASE with
lambda1 in {0.1, 0} 1/(ns pN). Seed of replicate r: 100 r + 7 (simulation), +11 (sampler).
Supports the MD design discussion of the paper (designs vs. identifiability of lambda1).

Usage:
    OMP_NUM_THREADS=1 uv run python scripts/34_design_study.py [--total-ns 20] [--n-iter 6000]
        [--n-procs 16] [--n-reps 8] [--quick]
The paper used --total-ns 20 and --total-ns 400 (defaults: ~20 s each on 6 cores).

Output (results/34_design_study/):
    design_<total>ns.csv  one row per (design, lambda1 truth, replicate, quantity):
        design, lambda1_true_per_ns_per_pN, total_ns, rep, seed, events, quantity, q05, median, q95
        quantity in lambda1_per_ns_per_pN, lambda_40pN_per_ns, lambda_100pN_per_ns,
        kon0_per_ns, koff0_per_ns, lambda0_per_ns.
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr import design as DS
from cfdr.paths import results_dir

LAMBDA1_TRUTHS = (0.1, 0.0)


def job(a):
    des, l1, rep, seed, n_iter, total = a
    truth = dict(DS.BASE, lambda1=l1)
    cells = DS.simulate(des, truth, np.random.default_rng(seed), total)
    ev = DS.n_events(cells)
    ch = DS.amh(cells, seed + 11, n_iter)
    quantities = {
        "lambda1_per_ns_per_pN": ch[:, 5],
        "lambda_40pN_per_ns": (ch[:, 4] + ch[:, 5] * 40.0) * np.exp(-ch[:, 6] * 40.0),
        "lambda_100pN_per_ns": (ch[:, 4] + ch[:, 5] * 100.0) * np.exp(-ch[:, 6] * 100.0),
        "kon0_per_ns": np.exp(ch[:, 2]),
        "koff0_per_ns": np.exp(ch[:, 0]),
        "lambda0_per_ns": ch[:, 4],
    }
    rows = []
    for name, x in quantities.items():
        q05, med, q95 = np.percentile(x, [5, 50, 95])
        rows.append(
            dict(
                design=des,
                lambda1_true_per_ns_per_pN=l1,
                total_ns=total,
                rep=rep,
                seed=seed,
                events=ev,
                quantity=name,
                q05=q05,
                median=med,
                q95=q95,
            )
        )
    return rows


def print_summary(df):
    for d in DS.DESIGNS:
        for l1 in LAMBDA1_TRUTHS:
            S = df[(df.design == d) & (df.lambda1_true_per_ns_per_pN == l1)]
            q = {k: g for k, g in S.groupby("quantity")}
            a = q["lambda1_per_ns_per_pN"]
            w = {k: np.mean(g.q95 - g.q05) for k, g in q.items()}
            print(
                f"{d} l1={l1}: events~{int(np.median(a.events))}  "
                f"l1 med of medians {np.median(a['median']):.3f}  "
                f"mean 90%width {w['lambda1_per_ns_per_pN']:.3f}  "
                f"q05>0.02 in {int((a.q05 > 0.02).sum())}/{len(a)}  "
                f"lam(100) width {w['lambda_100pN_per_ns']:.3f}  "
                f"kon0 width {w['kon0_per_ns']:.2f}"
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--total-ns", type=float, default=20.0, help="MD time budget per design")
    ap.add_argument("--n-iter", type=int, default=6000)
    ap.add_argument("--n-procs", type=int, default=16)
    ap.add_argument("--n-reps", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="n_iter=1500, n_reps=2")
    args = ap.parse_args()
    if args.quick:
        args.n_iter, args.n_reps = 1500, 2

    jobs = [
        (d, l1, r, 100 * r + 7, args.n_iter, args.total_ns)
        for d in DS.DESIGNS
        for l1 in LAMBDA1_TRUTHS
        for r in range(args.n_reps)
    ]
    with Pool(args.n_procs) as pool:
        R = pool.map(job, jobs, chunksize=1)
    df = pd.DataFrame([row for rows in R for row in rows])
    out = results_dir(Path(__file__).stem) / f"design_{args.total_ns:g}ns.csv"
    df.to_csv(out, index=False)
    print_summary(df)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
