"""Convergence check of the MD design-study sampler (400 ns, design B, lambda1 = 0.1).

6 simulated datasets (seed = dataset index) x 4 adaptive-Metropolis chains (seed 1000 s + c),
run at 40000 and 150000 iterations. Reports the Gelman-Rubin Rhat of every parameter (on the
sampled scale u) and, from the pooled chains, the 90% coverage and median relative width of
lambda(F) at F = 20..120 pN. Justifies the iteration count of 34/35_design_*.

Usage:
    OMP_NUM_THREADS=1 uv run python scripts/37_design_convergence.py [--n-iter 40000 150000]
        [--n-procs 16] [--quick]
Default run: ~160 s on 6 cores.

Output (results/37_design_convergence/):
    rhat.csv      n_iter, dataset, seed, parameter, rhat
                  (parameter on the sampled scale: log_koff0, dx_off, log_kon0, dx_on,
                  lambda0, lambda1, lambda2)
    coverage.csv  n_iter, dataset, seed, coverage_lambda_90, rel_width_lambda_median
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr import design as DS
from cfdr.paths import results_dir

FG = np.array([20.0, 40, 60, 80, 100, 120])  # pN
TOTAL_NS = 400.0
N_DATASETS, N_CHAINS = 6, 4
U_NAMES = ["log_koff0", "dx_off", "log_kon0", "dx_on", "lambda0", "lambda1", "lambda2"]


def rhat(c):
    """Gelman-Rubin potential scale reduction; c is chains x draws."""
    n = c.shape[1]
    W = c.var(1, ddof=1).mean()
    B = n * c.mean(1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


def job(a):
    seed, ch_id, n_iter = a
    cells = DS.simulate("B", DS.BASE, np.random.default_rng(seed), TOTAL_NS)
    return DS.amh(cells, 1000 * seed + ch_id, n_iter)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--n-iter", type=int, nargs="+", default=[40000, 150000])
    ap.add_argument("--n-procs", type=int, default=16)
    ap.add_argument("--quick", action="store_true", help="n_iter 2000 5000")
    args = ap.parse_args()
    if args.quick:
        args.n_iter = [2000, 5000]

    tr = np.array([DS.lam(DS.BASE, F) for F in FG])
    rh, cv = [], []
    for n_iter in args.n_iter:
        jobs = [(s, c, n_iter) for s in range(N_DATASETS) for c in range(N_CHAINS)]
        with Pool(args.n_procs) as p:
            R = p.map(job, jobs, chunksize=1)
        for s in range(N_DATASETS):
            C = np.array(R[N_CHAINS * s : N_CHAINS * s + N_CHAINS])
            post = np.array([DS.lam(DS.draws_to_p(C.reshape(-1, 7)), F) for F in FG])
            lo, hi = np.percentile(post, [5, 95], 1)
            for i, name in enumerate(U_NAMES):
                rh.append(
                    dict(n_iter=n_iter, dataset=s, seed=s, parameter=name, rhat=rhat(C[:, :, i]))
                )
            cv.append(
                dict(
                    n_iter=n_iter,
                    dataset=s,
                    seed=s,
                    coverage_lambda_90=float(np.mean((lo <= tr) & (tr <= hi))),
                    rel_width_lambda_median=float(np.median((hi - lo) / tr)),
                )
            )
        rdf, cdf = pd.DataFrame(rh), pd.DataFrame(cv)
        r, c = rdf[rdf.n_iter == n_iter], cdf[cdf.n_iter == n_iter]
        print(
            n_iter,
            "max Rhat per dataset",
            [round(x, 2) for x in r.groupby("dataset").rhat.max()],
            "cov",
            c.coverage_lambda_90.mean().round(2),
            "relw",
            np.median(c.rel_width_lambda_median).round(2),
            flush=True,
        )
    out = results_dir(Path(__file__).stem)
    rdf.to_csv(out / "rhat.csv", index=False)
    cdf.to_csv(out / "coverage.csv", index=False)
    print(f"wrote {out}/rhat.csv, coverage.csv")


if __name__ == "__main__":
    main()
