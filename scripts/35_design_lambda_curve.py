"""MD design study, round 2: how well does each design recover the curve lambda(F)?

Same simulator, truth, seeds and sampler as 34_design_study (cfdr.design). For every replicate
it stores posterior quantiles of lambda(F) and of the birth fraction
f(F) = lambda / (lambda + (N - n) kon0 exp(-F dx_on / kBT)) at n = 3, at F = 20..120 pN,
plus corr(lambda1, lambda2). The printed table gives per design and truth the 90% coverage,
median relative width (q95 - q05) / truth and median relative error, averaged over forces.

Usage:
    OMP_NUM_THREADS=1 uv run python scripts/35_design_lambda_curve.py [--total-ns 100]
        [--n-iter 6000] [--n-procs 16] [--n-reps 8] [--quick]
The paper used --n-iter 150000 with --total-ns 20, 100 and 400 (the 6000 default is the
script's original default and is too short, see 37_design_convergence); 6000 iterations take
~20 s on 6 cores, 150000 about 3 min on 16 cores (estimated).

Output (results/35_design_lambda_curve/):
    lambda_curve_<total>ns.csv  one row per (design, lambda1 truth, replicate, force):
        design, lambda1_true_per_ns_per_pN, total_ns, rep, seed, force_pN,
        lambda_true_per_ns, lambda_q05_per_ns, lambda_median_per_ns, lambda_q95_per_ns,
        birth_fraction_true, birth_fraction_q05, birth_fraction_median, birth_fraction_q95,
        corr_lambda1_lambda2 (per replicate, repeated over forces)
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr import design as DS
from cfdr.paths import results_dir

FG = np.array([20.0, 40, 60, 80, 100, 120])  # pN
LAMBDA1_TRUTHS = (0.1, 0.0)
CURVES = (("lambda", DS.lam, "_per_ns"), ("birth_fraction", DS.birth_frac, ""))


def job(a):
    des, l1, rep, seed, n_iter, total = a
    truth = dict(DS.BASE, lambda1=l1)
    cells = DS.simulate(des, truth, np.random.default_rng(seed), total)
    ch = DS.amh(cells, seed + 11, n_iter)
    P = DS.draws_to_p(ch)
    corr = float(np.corrcoef(ch[:, 5], ch[:, 6])[0, 1])
    cols = {}
    for key, fn, unit in CURVES:
        post = np.array([fn(P, F) for F in FG])
        cols[f"{key}_true{unit}"] = np.array([fn(truth, F) for F in FG])
        lo, md, hi = np.percentile(post, [5, 50, 95], 1)
        cols[f"{key}_q05{unit}"], cols[f"{key}_median{unit}"], cols[f"{key}_q95{unit}"] = lo, md, hi
    return pd.DataFrame(
        dict(
            design=des,
            lambda1_true_per_ns_per_pN=l1,
            total_ns=total,
            rep=rep,
            seed=seed,
            force_pN=FG,
            **cols,
            corr_lambda1_lambda2=corr,
        )
    )


def print_summary(df):
    for key, _, unit in CURVES:
        print(
            f"== {key}: per design,truth: coverage90 | median rel.width (hi-lo)/truth | "
            f"median |med-truth|/truth, averaged over F in {FG.tolist()}"
        )
        tr, lo, md, hi = (df[f"{key}_{s}{unit}"] for s in ("true", "q05", "median", "q95"))
        cov, rw, er = (lo <= tr) & (tr <= hi), (hi - lo) / tr, abs(md - tr) / tr
        for d in DS.DESIGNS:
            for l1 in LAMBDA1_TRUTHS:
                m = (df.design == d) & (df.lambda1_true_per_ns_per_pN == l1)
                first = m & (df.force_pN == FG[0])
                print(
                    f"{d} l1={l1}: cov {cov[m].mean():.2f}  relwidth {np.median(rw[m]):.2f}  "
                    f"relerr {np.median(er[m]):.2f}  "
                    f"corr(l1,l2) {np.median(df.corr_lambda1_lambda2[first]):.2f}"
                )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--total-ns", type=float, default=100.0, help="MD time budget per design")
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
    df = pd.concat(R, ignore_index=True)
    out = results_dir(Path(__file__).stem) / f"lambda_curve_{args.total_ns:g}ns.csv"
    df.to_csv(out, index=False)
    print_summary(df)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
