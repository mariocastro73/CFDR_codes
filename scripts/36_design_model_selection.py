"""MD design study, round 3: can a design detect that force-induced nucleation exists?

Maximum-likelihood (Nelder-Mead, 6 random starts) fits of the full CFDR model and of a null
model on the sufficient-statistics likelihood of cfdr.design; dAIC = 2 (llF - llN) - 2 k,
detection if dAIC > 2 (strong if > 10). Designs A-E of 34_design_study, total MD time
20, 100 and 400 ns. Seed of replicate r: 100 r + 5 (simulation and optimiser starts).

--null all : null lambda(F) = 0 (lambda0 = lambda1 = 0, k = 3 extra parameters);
             null truth lambda0 = lambda1 = 0.
--null l1  : null lambda1 = 0 with lambda0, lambda2 free (k = 1); null truth lambda1 = 0.
--truth base  : cfdr.design.BASE (MD-scale slip-like set).
--truth catch : cfdr.design.BASE_CATCH (kon0 = 0.3, lambda0 = 0.1, lambda1 = 0.5; catch regime).
The paper used (all, base), (l1, base) and (l1, catch); default run ~10 min on 6 cores
(estimated from --n-reps 1: ~25 s).

Usage:
    OMP_NUM_THREADS=1 uv run python scripts/36_design_model_selection.py [--null all|l1]
        [--truth base|catch] [--n-reps 24] [--n-procs 16] [--total-ns 20 100 400] [--quick]

Output (results/36_design_model_selection/), suffix _l1 / _catch as selected:
    selection[_l1][_catch]_reps.csv       total_ns, design, truth, rep, seed, daic
                                          (truth: data simulated from the full or the null model)
    selection[_l1][_catch]_detection.csv  total_ns, design, truth, n_reps, daic_median,
                                          frac_daic_gt2, frac_daic_gt10
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from cfdr import design as DS
from cfdr.paths import results_dir

# Box for the optimiser, u = [log koff0, dx_off, log kon0, dx_on, lambda0, lambda1, lambda2].
LO = np.array([-6, 0.001, -6, 0.001, 0, 0, 0.001])
HI = np.array([6, 0.2, 6, 0.2, 5, 1, 0.05])


def mle(cells, free, null, rng, nstart=6):
    """Maximum log likelihood of the full model (free=True) or of the null model."""
    # Parameters not in idx stay at the reference u below (lambda0 = lambda1 = 0 in the null).
    idx = [0, 1, 2, 3] + ([4, 5, 6] if free else ([4, 6] if null == "l1" else []))

    def nll(x):
        u = np.array([0, 0.05, 0, 0.05, 0, 0, 0.025])
        u[idx] = np.clip(x, LO[idx], HI[idx])
        ll = DS.loglik(u, cells)
        return -ll if np.isfinite(ll) else 1e12

    best = np.inf
    for _ in range(nstart):
        x0 = np.array(
            [
                rng.normal(0, 1),
                rng.uniform(0.01, 0.15),
                rng.normal(1, 1),
                rng.uniform(0.01, 0.15),
                rng.uniform(0, 1),
                rng.uniform(0, 0.2),
                rng.uniform(0.005, 0.05),
            ]
        )[idx]
        r = minimize(
            nll, x0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-5, fatol=1e-6)
        )
        best = min(best, r.fun)
    return -best


def job(a):
    des, truth, total, rep, seed, null, base = a
    rng = np.random.default_rng(seed)
    if truth == "full":
        p = dict(base)
    else:
        p = dict(base, lambda1=0.0, **({} if null == "l1" else dict(lambda0=0.0)))
    cells = DS.simulate(des, p, rng, total)
    lf = mle(cells, True, null, rng)
    ln = mle(cells, False, null, rng)
    daic = 2 * (lf - ln) - (2 if null == "l1" else 6)
    return dict(total_ns=total, design=des, truth=truth, rep=rep, seed=seed, daic=daic)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--null", choices=["all", "l1"], default="all")
    ap.add_argument("--truth", choices=["base", "catch"], default="base")
    ap.add_argument("--n-reps", type=int, default=24)
    ap.add_argument("--n-procs", type=int, default=16)
    ap.add_argument("--total-ns", type=float, nargs="+", default=[20.0, 100.0, 400.0])
    ap.add_argument("--quick", action="store_true", help="n_reps=2, total 20 ns only")
    args = ap.parse_args()
    if args.quick:
        args.n_reps, args.total_ns = 2, [20.0]
    base = DS.BASE_CATCH if args.truth == "catch" else DS.BASE

    jobs = [
        (d, t, T, r, 100 * r + 5, args.null, base)
        for T in args.total_ns
        for d in DS.DESIGNS
        for t in ("full", "null_model")
        for r in range(args.n_reps)
    ]
    with Pool(args.n_procs) as pool:
        R = pool.map(job, jobs, chunksize=1)
    df = pd.DataFrame(R)
    det = (
        df.groupby(["total_ns", "design", "truth"], sort=False)
        .daic.agg(
            n_reps="size",
            daic_median="median",
            frac_daic_gt2=lambda x: np.mean(x > 2),
            frac_daic_gt10=lambda x: np.mean(x > 10),
        )
        .reset_index()
    )
    stem = (
        "selection"
        + ("_l1" if args.null == "l1" else "")
        + ("_catch" if args.truth == "catch" else "")
    )
    out = results_dir(Path(__file__).stem)
    df.to_csv(out / f"{stem}_reps.csv", index=False)
    det.to_csv(out / f"{stem}_detection.csv", index=False)

    for T in args.total_ns:
        for d in DS.DESIGNS:
            f, n = (
                det.set_index(["total_ns", "design", "truth"]).loc[(T, d, t)]
                for t in ("full", "null_model")
            )
            print(
                f"T={T:.0f}ns {d}: full truth: median dAIC {f.daic_median:7.1f}  "
                f"P(dAIC>2) {f.frac_daic_gt2:.2f} P(>10) {f.frac_daic_gt10:.2f} | "
                f"null truth: median {n.daic_median:6.1f}  false pos P(>2) {n.frac_daic_gt2:.2f}"
            )
    print(f"wrote {out / stem}_reps.csv, _detection.csv")


if __name__ == "__main__":
    main()
