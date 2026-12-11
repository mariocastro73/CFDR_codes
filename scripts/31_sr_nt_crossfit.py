"""Full n(t) model cross-fit with the sliding-rebinding (SR) model as generator.

Data: 10 SR trajectories (N = 2, n in {0, 1, 2}, p10/p01 hidden) per condition of protocol
PROTO (90 in total), simulated with seed SEED; truth = SR lifetimes-only fit to the CFDR
const dataset (results/30_sr_lifetime_crossfit/sr_fit_const.json).
ML fits on the same n(t): SR (hidden-state path likelihood, k = 5) and CFDR (exact path
likelihood, n0 = 2, N profiled over 2..10, k = 8); multi-start (seeds 3000 + k) two-stage
Nelder-Mead. Paper: SM model-recovery table (n(t), SR-generated; summarised by scripts/42),
run for PROTO in const, ramp, sat and SEED in 1, 2, 3.
(CFDR-generated data with n up to 5 have zero SR(N = 2) likelihood; the reverse direction
uses N = 2 data, see scripts/32.)

Usage:
    OMP_NUM_THREADS=1 uv run python scripts/31_sr_nt_crossfit.py PROTO SEED [--quick]
Runtime: tens of minutes per dataset with the defaults (8 starts x 2 models, 16 processes).

Outputs (results/31_sr_nt_crossfit/):
    fit_<proto>_<seed>.json  best fits (read by scripts/42)
    fit_<proto>_<seed>.csv   one row per model: loglik, k, AIC, BIC (n = trajectories), best
                             parameters, start summary
    fits.csv                 concatenation of all fit_*.csv in the folder
"""

from functools import partial

import numpy as np

from cfdr import crossfit as X
from cfdr import sr_nt as NT
from cfdr.paths import RESULTS

SR_TRUTH = RESULTS / "30_sr_lifetime_crossfit" / "sr_fit_const.json"


def make_data(proto, seed, th):
    return NT.simulate(th, proto, 10, seed)


def header(D, cond, proto, seed, th):
    return (
        f"[{proto} s{seed}] trajectories={len(np.unique(D['traj']))} intervals={len(D['n'])} "
        f"max n={int(D['n'].max())} true SR ll={NT.loglik(th, D, cond, proto):.2f}"
    )


def main():
    th = np.array(X.load_json(SR_TRUTH)["x"])
    X.nt_crossfit_cli(__doc__, __file__, partial(make_data, th=th), partial(header, th=th))


if __name__ == "__main__":
    main()
