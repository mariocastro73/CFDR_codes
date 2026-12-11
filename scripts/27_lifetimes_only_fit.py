"""Refit the synthetic datasets of scripts/23 using only the lifetimes.

Observable: absorption time per trajectory (censoring time when unabsorbed); n0 = 5 known,
N marginalised (cfdr.lifetime_lik). Quantifies how much information n(t) adds over the
lifetime observable (reply to referees R1.1 / R2.4; coverage study with scripts/44).
Twelve Nelder-Mead optimisations from prior draws pick the starting points of the four
adaptive Metropolis chains: random-walk chains started from prior draws got stuck in poor
local modes for the ramp and saturating protocols.

Usage:
    OMP_NUM_THREADS=1 uv run python scripts/27_lifetimes_only_fit.py {const,ramp,sat}
        [--seed 2026] [--n-iter 30000] [--n-procs 12] [--quick]
Reads results/23_synthetic_protocols/data_<tag>.npz (tag = proto, or proto_s<seed>).
Runtime: --quick (2000 iterations) ~2 min for const on 3 processes; the optimisation stage
is not shortened (the chain starts stay unchanged); the chains scale linearly in --n-iter.

Outputs (results/27_lifetimes_only_fit/):
    chains_<tag>.npz   chains (4 x n_iter/2 x 7, physical units), rhat, params, optima
                       (log posterior of the 12 optima); read by scripts/44
    summary_<tag>.csv  posterior summary per parameter
    draws_<tag>.csv    every 20th draw of each chain
    optima_<tag>.csv   log posterior and parameters (u coordinates) of the 12 optima
"""

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from cfdr import lifetime_lik as L
from cfdr import protocols as P
from cfdr.paths import results_dir, synthetic_dataset
from cfdr.ramp import PN
from cfdr.ramp_inference import draws_table, posterior_summary

N_ITER, SEED, N_PROCS, N_CHAINS, N_OPT = 30000, 2026, 12, 4, 12
QUICK_ITER = 2000
U_COLS = ["log_koff0", "dx_off", "log_kon0", "dx_on", "lambda0", "lambda1", "lambda2"]

_log_post = None  # set in each worker by _init (the closure itself cannot be pickled)


def _init(S):
    global _log_post
    _log_post = L.make_log_post(S)


def chain(a):
    return P.amh(None, *a, log_post_fn=_log_post)


def opt(sd):
    """Nelder-Mead from a prior draw."""
    u0 = P.prior_draw(np.random.default_rng(sd))

    def f(u):
        return -_log_post(u) if np.isfinite(_log_post(u)) else 1e9

    r = minimize(f, u0, method="Nelder-Mead", options=dict(maxfev=600, xatol=1e-3, fatol=1e-3))
    return -r.fun, r.x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("proto", choices=["const", "ramp", "sat"])
    ap.add_argument("--seed", type=int, default=SEED, help=f"dataset seed of scripts/23 ({SEED})")
    ap.add_argument("--n-iter", type=int, default=None, help=f"iterations per chain ({N_ITER})")
    ap.add_argument("--n-procs", type=int, default=N_PROCS, help=f"pool size ({N_PROCS})")
    ap.add_argument("--quick", action="store_true", help=f"{QUICK_ITER} iterations")
    a = ap.parse_args()
    proto, seed = a.proto, a.seed
    n_iter = a.n_iter or (QUICK_ITER if a.quick else N_ITER)
    tag = proto if seed == SEED else f"{proto}_s{seed}"
    out_dir = results_dir(Path(__file__).stem)

    d = np.load(synthetic_dataset(tag))
    cond, life = d["cond_"], d["life_"]
    cens = ~np.isfinite(life)
    T = np.where(cens, [P.tmax(proto, P.CONDS[proto][c]) for c in cond], life)
    S = L.prepare(proto, cond, T, cens)
    _init(S)

    t0 = time.time()
    _log_post(np.array([np.log(0.1), 0.5, np.log(0.02), 0.2, 0.02, 0.08, 0.08]))
    print(
        f"[{proto} s{seed}] one eval {time.time() - t0:.2f}s; cens {int(cens.sum())}/{len(T)}",
        flush=True,
    )
    t0 = time.time()
    with Pool(a.n_procs, initializer=_init, initargs=(S,)) as pool:
        O = pool.map(opt, [seed + 100 + k for k in range(N_OPT)])
    O.sort(key=lambda z: -z[0])
    print("optima logp:", np.round([o[0] for o in O], 1), flush=True)
    with Pool(min(a.n_procs, N_CHAINS), initializer=_init, initargs=(S,)) as pool:
        chs = pool.map(chain, [(seed + 17 * c, n_iter, O[c][1]) for c in range(N_CHAINS)])
    rh = P.rhat(chs)
    phys = [P.to_phys(c) for c in chs]
    x = np.vstack(phys)
    np.savez_compressed(
        out_dir / f"chains_{tag}.npz",
        chains=np.array(phys),
        rhat=rh,
        params=PN,
        optima=np.array([o[0] for o in O]),
    )
    summ = posterior_summary(x, rh, P.TRUE)
    summ.to_csv(out_dir / f"summary_{tag}.csv", index=False)
    draws_table(phys).to_csv(out_dir / f"draws_{tag}.csv", index=False)
    pd.DataFrame(
        [
            dict(rank=i, log_post=o[0], **dict(zip(U_COLS, o[1], strict=True)))
            for i, o in enumerate(O)
        ]
    ).to_csv(out_dir / f"optima_{tag}.csv", index=False)

    print(f"elapsed {time.time() - t0:.0f}s")
    for r in summ.itertuples():
        print(
            f"  {r.parameter:8s} true={r.true:7.3f} med={r.median:8.4f}"
            f" 90%=[{r.q05:.4f},{r.q95:.4f}]"
            f" sd={r.sd:.4f} Rhat={r.rhat:.3f}"
        )
    print(f"wrote {out_dir}/{{chains,summary,draws,optima}}_{tag}.*")


if __name__ == "__main__":
    main()
