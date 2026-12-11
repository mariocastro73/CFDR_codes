"""MD fit: catch trajectory, saturating force model Finf (1 - exp(-B t)).

Paper: posterior of the CFDR parameters from one steered-MD contact-count trajectory (SM section
"CFDR applied to contact counts from published MD movies"). Model: CFDR frame likelihood
(cfdr.md_frame) with N marginalised, adaptive Metropolis (cfdr.md_infer), 4 chains, experimental-
scale lambda2 prior (lambda2 <= 1/pN).

Usage: OMP_NUM_THREADS=1 uv run python scripts/16_md_fit_catch_sat.py [n_iter]
       [--quick] [--n-procs P]
Default: n_iter=10000 per chain (first half discarded), 4 chains in parallel. --quick: n_iter=400.
Runtime: --quick 112 s; default estimated ~45 min (linear in n_iter), 4 processes.
Outputs (results/16_md_fit_catch_sat/, prefix catch_sat): .json, _chains.npz, _summary.csv,
_draws.csv, _N_posterior.csv, _eff_rates.csv (see cfdr.md_infer.run_fit).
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
    run_fit(
        "catch_sat",
        [("catch", "sat")],
        n_iter=400 if a.quick else a.n_iter,
        outdir=results_dir(Path(__file__).stem),
        n_procs=a.n_procs,
    )


if __name__ == "__main__":
    main()
