"""Is lambda1 identifiable from MD-like data with the MD-scale lambda2 prior (lambda2 <= 0.05/pN)?

Synthetic truth: koff0=1.7/ns, dx_off=0.09 nm, kon0=6/ns, dx_on=0.03 nm, lambda0=0.3/ns,
lambda2=0.025/pN (lambda2 F ~ 2.5 at 100 pN) and lambda1 = 0.1/(ns pN) or 0; N=6, n0=3.
Designs (cfdr.md_synth): md_catch_const (one trajectory, MD frame spacing) and multiF
(30 trajectories at 20-120 pN); the slow designs (slip ramp, catch sat) are not run.
One chain per replicate (no Rhat), sampler cfdr.md_infer.amh with N marginalised.
Paper: SM section "CFDR applied to contact counts from published MD movies" (lambda1 detection).

Usage: OMP_NUM_THREADS=1 uv run python scripts/21_md_synthetic_lambda1.py [n_iter] [n_procs]
       [--quick]
Default: n_iter=6000, n_procs=6, replicates md_catch_const 8, multiF 4 for each lambda1.
--quick: n_iter=300, 2 replicates per design.
Runtime: n_iter=300 with default replicates 11 s on 6 processes; default estimated ~4 min.
Outputs (results/21_md_synthetic_lambda1/):
  fits.csv     one row per replicate and parameter: posterior q05/median/q95 on the sampler
               scale (log_koff0, log_kon0 are natural logs of 1/ns rates), true value on the same
               scale, number of jumps and P(lambda1 > 0.01).
  summary.csv  per design and true lambda1: replicates, jumps per replicate, mean
               P(lambda1 > 0.01) and its prior value, number of 90% CIs with lower end > 0.01,
               lambda2 90% CI width relative to the prior width (0.049/pN).
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr import md_data as MD
from cfdr import md_infer as MI
from cfdr import md_synth as S
from cfdr.paths import results_dir

L2 = 0.05  # MD-scale lambda2 prior bound
BASE = dict(koff0=1.7, dx_off=0.09, kon0=6.0, dx_on=0.03, lambda0=0.3, lambda1=0.1, lambda2=0.025)
REPS = {"md_catch_const": 8, "multiF": 4}
L1_THRESHOLD = 0.01  # 1/(ns pN): lambda1 counted as "present" above this
SCALE_NAMES = ["log_koff0", "dx_off", "log_kon0", "dx_on", "lambda0", "lambda1", "lambda2"]


def job(a):
    name, l1, seed, n_iter = a
    MI.L2MAX = L2  # worker-side global, see cfdr.md_infer
    truth = dict(BASE, lambda1=l1)
    rng = np.random.default_rng(seed)
    Fs = S.designs()[name]
    data = []
    for F in Fs:
        n = S.simulate(F, truth, rng)
        data.append((n, F[: len(n) - 1]))
    ch = MI.amh([dict(trajs=data, dt=MD.DT)], 1.0, seed + 7, n_iter)
    lo, med, hi = np.percentile(ch, [5, 50, 95], 0)
    return dict(
        design=name,
        l1_true=l1,
        seed=seed,
        jumps=sum(int((np.diff(n) != 0).sum()) for n, _ in data),
        lo=lo.tolist(),
        med=med.tolist(),
        hi=hi.tolist(),
        p_l1=float((ch[:, 5] > L1_THRESHOLD).mean()),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("n_iter", nargs="?", type=int, default=6000, help="iterations per chain")
    ap.add_argument("n_procs", nargs="?", type=int, default=6, help="pool size")
    ap.add_argument("--quick", action="store_true", help="n_iter=300, 2 replicates per design")
    a = ap.parse_args()
    n_iter = 300 if a.quick else a.n_iter
    reps = {k: 2 for k in REPS} if a.quick else REPS
    out_dir = results_dir(Path(__file__).stem)
    jobs = [
        (k, l1, 1000 * i + r + (500 if l1 == 0 else 0), n_iter)
        for l1 in (0.1, 0.0)
        for i, k in enumerate(reps)
        for r in range(reps[k])
    ]
    with Pool(a.n_procs) as pool:
        out = pool.map(job, jobs, chunksize=1)

    rows = []
    for o in out:
        truth = dict(BASE, lambda1=o["l1_true"])
        tr = [truth[k] for k in MI.PN]
        tr[0], tr[2] = np.log(tr[0]), np.log(tr[2])
        for j, nm in enumerate(SCALE_NAMES):
            rows.append(
                dict(
                    design=o["design"],
                    lambda1_true_per_ns_per_pN=o["l1_true"],
                    seed=o["seed"],
                    jumps=o["jumps"],
                    p_lambda1_gt_threshold=o["p_l1"],
                    parameter=nm,
                    unit=MI.UNITS[MI.PN[j]],
                    true=tr[j],
                    q05=o["lo"][j],
                    median=o["med"][j],
                    q95=o["hi"][j],
                )
            )
    pd.DataFrame(rows).to_csv(out_dir / "fits.csv", index=False)

    prior_p = float((np.abs(np.random.default_rng(0).normal(0, 0.1, 100000)) > 0.01).mean())
    summ = []
    for k in reps:
        for l1 in (0.1, 0.0):
            R = [o for o in out if o["design"] == k and o["l1_true"] == l1]
            lo, hi, med = (np.array([o[x] for o in R]) for x in ("lo", "hi", "med"))
            jumps = np.mean([o["jumps"] for o in R])
            p_mean = np.mean([o["p_l1"] for o in R])
            n_excl = int((lo[:, 5] > 0.01).sum())
            l2w = np.mean(hi[:, 6] - lo[:, 6]) / 0.049
            print(f"\n== {k}  lambda1_true={l1}  reps={len(R)} jumps/rep={jumps:.0f}")
            print(
                f"  lambda1 medians: {np.round(np.sort(med[:, 5]), 3)} | P(l1>0.01): mean "
                f"{p_mean:.2f} (prior {prior_p:.2f}) | 90% CI excludes 0.01 (lo>0.01): "
                f"{n_excl}/{len(R)}"
            )
            print(f"  lambda2 CI width / prior width: {l2w:.2f}")
            summ.append(
                dict(
                    design=k,
                    lambda1_true_per_ns_per_pN=l1,
                    reps=len(R),
                    jumps_per_rep=jumps,
                    p_lambda1_gt_threshold_mean=p_mean,
                    p_lambda1_gt_threshold_prior=prior_p,
                    n_ci_lower_gt_threshold=n_excl,
                    lambda2_width_over_prior_width=l2w,
                )
            )
    pd.DataFrame(summ).to_csv(out_dir / "summary.csv", index=False)


if __name__ == "__main__":
    main()
