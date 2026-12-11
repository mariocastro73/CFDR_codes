"""Single-system MD fits with the MD-scale lambda2 prior (lambda2 <= 0.05/pN).

Paper: per-trajectory MD posteriors (SM section "CFDR applied to contact counts from published MD
movies"); same fits as 14-16 but with lambda2 bounded so that lambda2 F ~ 1-5 at ~100 pN.
Fits: catch constant force, catch saturating force, slip linear ramp; 4 parallel chains each.

Usage: OMP_NUM_THREADS=1 uv run python scripts/22_md_fit_single_lambda2_prior.py [n_iter] [--quick]
       [--n-procs P]
Default: n_iter=10000 per chain. --quick: n_iter=400.
Runtime: --quick 134 s; default estimated ~55 min (linear in n_iter), 4 processes.
Outputs (results/22_md_fit_single_lambda2_prior/, prefixes catch_const_l2, catch_sat_l2,
slip_ramp_l2): .json, _chains.npz, _summary.csv, _draws.csv, _N_posterior.csv, _eff_rates.csv
(see cfdr.md_infer.run_fit).
"""

import argparse
from pathlib import Path

from cfdr.md_infer import run_fit
from cfdr.paths import results_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("n_iter", nargs="?", type=int, default=10000, help="iterations per chain")
    ap.add_argument("--quick", action="store_true", help="n_iter=400 smoke test")
    ap.add_argument("--n-procs", type=int, default=None, help="pool size (default: one per chain)")
    a = ap.parse_args()
    n_iter = 400 if a.quick else a.n_iter
    out = results_dir(Path(__file__).stem)
    for name, spec in (
        ("catch_const_l2", ("catch", "const")),
        ("catch_sat_l2", ("catch", "sat")),
        ("slip_ramp_l2", ("slip", "ramp")),
    ):
        run_fit(name, [spec], n_iter=n_iter, l2max=0.05, outdir=out, n_procs=a.n_procs)


if __name__ == "__main__":
    main()
