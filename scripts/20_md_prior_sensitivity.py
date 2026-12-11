"""Prior-width sensitivity of the MD fits: prior widths scaled by w = 0.5 and 2 (w = 1: base run).

Paper: robustness of the MD posteriors to the prior (SM section "CFDR applied to contact counts
from published MD movies"). Fits, all with the MD-scale lambda2 prior (lambda2 <= 0.05/pN):
catch constant force alone (base run: 22_md_fit_single_lambda2_prior) and joint slip ramp + catch
constant (base run: 18_md_fit_joint_const). Four fits, each with 4 parallel chains.

Usage: OMP_NUM_THREADS=1 uv run python scripts/20_md_prior_sensitivity.py [n_iter] [--quick]
       [--n-procs P]
Default: n_iter=10000 per chain. --quick: n_iter=400.
Runtime: --quick 92 s; default estimated ~40 min (linear in n_iter), 4 processes.
Outputs (results/20_md_prior_sensitivity/, prefixes catch_const_w{w}, joint_const_w{w}): .json,
_chains.npz, _summary.csv, _draws.csv, _N_posterior.csv, _eff_rates.csv (see cfdr.md_infer.run_fit).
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
    for w in (0.5, 2.0):
        for name, specs in (
            ("catch_const", [("catch", "const")]),
            ("joint_const", [("slip", "ramp"), ("catch", "const")]),
        ):
            run_fit(
                f"{name}_w{w}",
                specs,
                n_iter=n_iter,
                w=w,
                l2max=0.05,
                outdir=out,
                n_procs=a.n_procs,
            )


if __name__ == "__main__":
    main()
