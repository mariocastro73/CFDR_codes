"""Synthetic validation of the MD frame likelihood: MD design versus a multi-force design.

Question: is the poor identifiability of the MD fits due to the design (one trajectory, one force
history, few events) or to the method? Synthetic truth cfdr.md_synth.TRUE (close to the catch-const
posterior medians), N=6 sites, n0=3, MD frame spacing; experimental-scale lambda2 prior (<= 1/pN).
Designs: the three MD force fits (one trajectory each) and multiF (30 trajectories at 20-120 pN).
One chain per replicate (no Rhat), single-system sampler cfdr.md_infer.amh with N marginalised.
Paper: SM section "CFDR applied to contact counts from published MD movies" (identifiability).

Usage: OMP_NUM_THREADS=1 uv run python scripts/17_md_synthetic_validation.py [n_iter] [n_procs]
       [--quick]
Default: n_iter=6000, n_procs=12, replicates md_catch_const 12, md_slip_ramp 6, md_catch_sat 6,
multiF 6. --quick: n_iter=300, 2 replicates per design.
Runtime: --quick 66 s on 6 processes; default not timed (hours of CPU; slip/sat designs dominate).
Outputs (results/17_md_synthetic_validation/):
  fits.csv     one row per replicate and parameter: posterior q05/median/q95 and true value.
  summary.csv  per design and parameter: mean 90% CI width relative to the prior 90% width
               (log scale for koff0, kon0) and 90% coverage of the truth.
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

REPS = {"md_catch_const": 12, "md_slip_ramp": 6, "md_catch_sat": 6, "multiF": 6}


def job(a):
    name, seed, n_iter = a
    MI.L2MAX = 1.0  # experimental-scale lambda2 prior, needed for TRUE lambda2 = 0.5
    rng = np.random.default_rng(seed)
    Fs = S.designs()[name]
    trajs = [(S.simulate(F, S.TRUE, rng), F) for F in Fs]
    data = [(n, F[: len(n) - 1]) for n, F in trajs]
    jumps = sum(int((np.diff(n) != 0).sum()) for n, _ in data)
    ch = MI.amh([dict(trajs=data, dt=MD.DT)], 1.0, seed + 7, n_iter)
    ch[:, 0] = np.exp(ch[:, 0])
    ch[:, 2] = np.exp(ch[:, 2])
    lo, med, hi = np.percentile(ch, [5, 50, 95], 0)
    return dict(
        design=name,
        seed=seed,
        jumps=jumps,
        nmax=int(max(n.max() for n, _ in data)),
        lo=lo.tolist(),
        med=med.tolist(),
        hi=hi.tolist(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("n_iter", nargs="?", type=int, default=6000, help="iterations per chain")
    ap.add_argument("n_procs", nargs="?", type=int, default=12, help="pool size")
    ap.add_argument("--quick", action="store_true", help="n_iter=300, 2 replicates per design")
    a = ap.parse_args()
    n_iter = 300 if a.quick else a.n_iter
    reps = {k: 2 for k in REPS} if a.quick else REPS
    out_dir = results_dir(Path(__file__).stem)
    jobs = [(k, 100 * i + r, n_iter) for i, (k, nr) in enumerate(reps.items()) for r in range(nr)]
    with Pool(a.n_procs) as pool:
        out = pool.map(job, jobs, chunksize=1)

    MI.L2MAX = 1.0
    rng = np.random.default_rng(0)
    P = np.array([MI.prior_draw(rng, 1, 1.0) for _ in range(100000)])
    P[:, 0] = np.exp(P[:, 0])
    P[:, 2] = np.exp(P[:, 2])
    plo, phi = np.percentile(P, [5, 95], 0)
    tr = np.array([S.TRUE[k] for k in MI.PN])
    unit = [MI.UNITS[k] for k in MI.PN]

    rows = [
        dict(
            design=o["design"],
            seed=o["seed"],
            jumps=o["jumps"],
            nmax=o["nmax"],
            parameter=nm,
            unit=unit[j],
            true=tr[j],
            q05=o["lo"][j],
            median=o["med"][j],
            q95=o["hi"][j],
        )
        for o in out
        for j, nm in enumerate(MI.PN)
    ]
    pd.DataFrame(rows).to_csv(out_dir / "fits.csv", index=False)

    summ = []
    for k in reps:
        R = [o for o in out if o["design"] == k]
        lo, hi = np.array([o["lo"] for o in R]), np.array([o["hi"] for o in R])
        jumps = np.mean([o["jumps"] for o in R])
        print(f"\n== {k}: reps={len(R)} jumps/rep={jumps:.0f}")
        print("param      truth  width/priorwidth(log)  cov90")
        for j, nm in enumerate(MI.PN):
            if nm in ("koff0", "kon0"):
                w = np.mean(np.log(hi[:, j] / lo[:, j])) / np.log(phi[j] / plo[j])
            else:
                w = np.mean(hi[:, j] - lo[:, j]) / (phi[j] - plo[j])
            cov = ((lo[:, j] <= tr[j]) & (tr[j] <= hi[:, j])).mean()
            print(f"{nm:8s} {tr[j]:7.3f} {w:10.2f} {cov:10.2f}")
            summ.append(
                dict(
                    design=k,
                    parameter=nm,
                    unit=unit[j],
                    true=tr[j],
                    reps=len(R),
                    jumps_per_rep=jumps,
                    width_over_prior_width=w,
                    width_scale="log" if nm in ("koff0", "kon0") else "linear",
                    cov90=cov,
                )
            )
    pd.DataFrame(summ).to_csv(out_dir / "summary.csv", index=False)


if __name__ == "__main__":
    main()
