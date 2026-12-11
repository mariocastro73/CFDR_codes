"""Full n(t) model cross-fit, reverse direction: CFDR with N = 2 as generator.

Data: 10 CFDR trajectories (N = 2, n0 = 2, truth cfdr.protocols.TRUE) per condition of protocol
PROTO (90 in total); condition i uses the random stream default_rng(100 * SEED + i).
ML fits on the same n(t), with the same code as scripts/31: SR (k = 5) and CFDR (n0 = 2,
N profiled over 2..10, k = 8). Paper: SM model-recovery table (n(t), CFDR(N=2)-generated;
summarised by scripts/42), run for PROTO in const, ramp, sat and SEED in 1, 2, 3.

Usage:
    OMP_NUM_THREADS=1 uv run python scripts/32_cfdr_nt_reverse_crossfit.py PROTO SEED [--quick]
Runtime: tens of minutes per dataset with the defaults (8 starts x 2 models, 16 processes).

Outputs (results/32_cfdr_nt_reverse_crossfit/):
    fit_<proto>_<seed>.json  best fits (read by scripts/42)
    fit_<proto>_<seed>.csv   one row per model: loglik, k, AIC, BIC (n = trajectories), best
                             parameters, start summary
    fits.csv                 concatenation of all fit_*.csv in the folder
"""

import numpy as np

from cfdr import crossfit as X
from cfdr import protocols as P
from cfdr.ramp import concat, simulate_ramp

N_GEN, N0_GEN, N_PER = 2, 2, 10


def make_data(proto, seed):
    parts = [
        simulate_ramp(
            0.0,
            0.0,
            N_PER,
            N_GEN,
            N0_GEN,
            P.TRUE,
            P.KBT,
            P.tmax(proto, c),
            np.random.default_rng(seed * 100 + i),
            Ffun=P.Ffun(proto, c),
        )
        for i, c in enumerate(P.CONDS[proto])
    ]
    return concat(parts), np.repeat(np.arange(len(parts)), N_PER)


def header(D, cond, proto, seed):
    return (
        f"[{proto} s{seed}] trajectories={len(np.unique(D['traj']))} intervals={len(D['n'])} "
        f"max n={int(D['n'].max())}"
    )


def main():
    X.nt_crossfit_cli(__doc__, __file__, make_data, header)


if __name__ == "__main__":
    main()
