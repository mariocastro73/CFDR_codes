"""Posterior predictive check of the protocol fits (scripts/23), dense version.

For one protocol (const, ramp or sat) draw posterior samples (parameters and N) from
results/23_synthetic_protocols/chains_<proto>.npz, simulate the design again and compare with
the observed data in results/23_synthetic_protocols/data_<proto>.npz. The statistic is the
rupture force F* (ramp) or the lifetime of absorbed trajectories (const, sat). The predictive
band is the 5-95% range of the mean over as many replicates as were observed in that condition.

Usage:
    OMP_NUM_THREADS=1 uv run python scripts/53_protocol_ppc.py {const,ramp,sat}
        [--n-draw 300] [--n-rep 60] [--n-procs 24] [--quick]
Runtime: under a minute with 24 processes. Seed: draws rng(1); replicate seed 1000 * condition + k.

Outputs (results/53_protocol_ppc/):
    ppc_<proto>.csv         per condition: observed mean and SEM, predictive mean, q05, q95,
                            inside (0/1), p_value (fraction of predictive means >= observed)
    pooled_<proto>.csv      condition, value: pooled predictive values (for the distributions)
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr import protocols as P
from cfdr.paths import RESULTS, results_dir
from cfdr.ramp import PN, simulate_ramp

_G = {}


def _statistic(proto, r):
    if proto == "ramp":
        return r["Fstar"]
    v = np.full(r["Fstar"].shape, np.nan)
    last = {t: i for i, t in enumerate(r["traj"])}
    for t, i in last.items():
        if r["evt"][i] == 0 and r["n"][i] == 1:
            v[t] = r["te"][i]
    return v


def _one(args):
    proto, i, ci, nrep, seed = args
    chains, nidx, ndraw = _G["chains"], _G["N_idx"], _G["N_draw"]
    theta = dict(zip(PN, chains.reshape(-1, 7)[nidx[i]], strict=True))
    c = P.CONDS[proto][ci]
    r = simulate_ramp(
        0.0, 0.0, nrep, int(ndraw[i]), P.N0, theta, P.KBT, P.tmax(proto, c),
        np.random.default_rng(seed), Ffun=P.Ffun(proto, c),
    )  # fmt: skip
    return _statistic(proto, r)


def _init(chains, nidx, ndraw):
    _G.update(chains=chains, N_idx=nidx, N_draw=ndraw)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("proto", choices=["const", "ramp", "sat"])
    parser.add_argument("--n-draw", type=int, default=300)
    parser.add_argument("--n-rep", type=int, default=60)
    parser.add_argument("--n-procs", type=int, default=24)
    parser.add_argument("--quick", action="store_true", help="30 draws x 10 replicates.")
    args = parser.parse_args()
    if args.quick:
        args.n_draw, args.n_rep = 30, 10
    proto = args.proto
    src = RESULTS / "23_synthetic_protocols"
    data = np.load(src / f"data_{proto}.npz")
    z = np.load(src / f"chains_{proto}.npz")
    cond = data["cond_"]
    obs_all = data["fstar_"] if proto == "ramp" else data["life_"]
    conds = P.CONDS[proto]
    pick = np.random.default_rng(1).choice(len(z["N_idx"]), args.n_draw, replace=False)
    jobs = [
        (proto, int(i), ci, args.n_rep, 1000 * ci + k)
        for ci in range(len(conds))
        for k, i in enumerate(pick)
    ]
    with Pool(args.n_procs, _init, (z["chains"], z["N_idx"], z["N_draw"])) as pool:
        res = pool.map(_one, jobs, chunksize=20)
    res = [res[ci * len(pick) : (ci + 1) * len(pick)] for ci in range(len(conds))]

    rows, pooled = [], []
    for ci, c in enumerate(conds):
        obs = obs_all[cond == ci]
        nob = int(np.isfinite(obs).sum())
        means = np.array(
            [np.nanmean(v[:nob]) if np.isfinite(v[:nob]).any() else np.nan for v in res[ci]]
        )
        lo, hi = np.nanpercentile(means, [5, 95])
        om = np.nanmean(obs)
        rows.append(
            {
                "condition": c,
                "n_observed": nob,
                "observed_mean": om,
                "observed_sem": np.nanstd(obs) / np.sqrt(max(nob, 1)),
                "predictive_mean": np.nanmean(means),
                "q05": lo,
                "q95": hi,
                "inside": int(lo <= om <= hi),
                "p_value": np.nanmean(means >= om),
            }
        )
        v = np.concatenate(res[ci])
        pooled.append(pd.DataFrame({"condition": c, "value": v[np.isfinite(v)]}))
    out = results_dir(Path(__file__).stem)
    pd.DataFrame(rows).to_csv(out / f"ppc_{proto}.csv", index=False)
    pd.concat(pooled).to_csv(out / f"pooled_{proto}.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
