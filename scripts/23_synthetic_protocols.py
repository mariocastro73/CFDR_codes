"""Synthetic study of the paper design under different force protocols (full n(t) observed).

90 trajectories = 10 x 9 conditions, same truth and priors as the paper, N marginalised
(cfdr.protocols). Four adaptive Metropolis chains; 800 posterior draws of N.
    v5    : the paper constant-force CSV (data/synthetic/catch_trajectories.csv) subsampled to
            10 trajectories per force as in scripts/03 (sampler/likelihood check)
    const : new constant-force data from the same generator (control)
    ramp  : linear ramps F = k t;   sat : saturating F = F_inf (1 - exp(-t/3 s))
Seeds other than 2026 give the replicate datasets of the variability and coverage studies
(scripts/25, 26, 44); the tag is then <proto>_s<seed>.

Usage:
    OMP_NUM_THREADS=1 uv run python scripts/23_synthetic_protocols.py {v5,const,ramp,sat}
        [--n-iter 40000] [--seed 2026] [--n-procs 4] [--quick]
Runtime: --quick (2000 iterations) ~5 s for const; the default 40000 iterations scale
linearly (~2 min for const; ramp/sat have more intervals and take longer).

Outputs:
    results/23_synthetic_protocols/data_<tag>.npz    dataset (cfdr.paths.synthetic_dataset):
        interval arrays + cond_, life_, fstar_ (not for v5); read by scripts 27, 28, 30
    results/23_synthetic_protocols/chains_<tag>.npz  chains (4 x n_iter/2 x 7, physical
        units), rhat, N_idx, N_draw, params; read by scripts 25, 26, 44
    results/23_synthetic_protocols/summary_<tag>.csv     posterior summary per parameter
    results/23_synthetic_protocols/N_posterior_<tag>.csv posterior of N (800 draws)
    results/23_synthetic_protocols/draws_<tag>.csv       every 20th draw of each chain
"""

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr import protocols as P
from cfdr.paths import DATA, results_dir, synthetic_dataset
from cfdr.ramp import PN
from cfdr.ramp_inference import draws_table, posterior_summary

N_ITER, SEED, N_PROCS, N_CHAINS = 40000, 2026, 4, 4
QUICK_ITER = 2000


def chain(a):
    return P.amh(*a)


def load_v5():
    """Paper constant-force trajectories, 10 per force (same subsample as scripts/03)."""
    df = pd.read_csv(DATA / "synthetic" / "catch_trajectories.csv")
    rng = np.random.default_rng(789)
    parts = []
    for _, g in df.groupby("force_value"):
        ids = g["trajectory_id"].unique()
        ids = rng.choice(ids, 10, replace=False) if len(ids) > 10 else ids
        parts.append(g[g["trajectory_id"].isin(ids)])
    return P.csv_to_D(pd.concat(parts, ignore_index=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("proto", choices=["v5", "const", "ramp", "sat"])
    ap.add_argument("--n-iter", type=int, default=None, help=f"iterations per chain ({N_ITER})")
    ap.add_argument("--seed", type=int, default=SEED, help=f"dataset/chain seed ({SEED})")
    ap.add_argument("--n-procs", type=int, default=N_PROCS, help=f"pool size ({N_PROCS})")
    ap.add_argument("--quick", action="store_true", help=f"{QUICK_ITER} iterations")
    a = ap.parse_args()
    proto, seed = a.proto, a.seed
    n_iter = a.n_iter or (QUICK_ITER if a.quick else N_ITER)
    tag = proto if seed == SEED else f"{proto}_s{seed}"
    out_dir = results_dir(Path(__file__).stem)

    if proto == "v5":
        D = load_v5()
        Dfit = D
        cond = life = fs = None
    else:
        D, cond, life, fs = P.make_data(proto, seed)
        Dfit = P.refine(D, proto, cond)
    nt = len(np.unique(D["traj"]))
    print(
        f"[{proto}] trajectories={nt} intervals={len(D['n'])} (fit intervals {len(Dfit['n'])})"
        f" max n={int(D['n'].max())}",
        flush=True,
    )
    if life is not None:
        print(
            f"  absorbed {int(np.isfinite(life).sum())}/{nt};"
            f" mean life of absorbed {np.nanmean(life):.1f} s",
            flush=True,
        )
    extra = {} if cond is None else dict(cond_=cond, life_=life, fstar_=fs)
    np.savez_compressed(synthetic_dataset(tag), **D, **extra)

    t0 = time.time()
    with Pool(a.n_procs) as pool:
        chs = pool.map(chain, [(Dfit, seed + 17 * c, n_iter) for c in range(N_CHAINS)])
    rh = P.rhat(chs)
    phys = [P.to_phys(c) for c in chs]
    x = np.vstack(phys)
    rng = np.random.default_rng(seed + 5)
    idx = rng.choice(len(x), 800, replace=False)
    Ns = np.array([P.draw_N(Dfit, x[i], rng) for i in idx])
    np.savez_compressed(
        out_dir / f"chains_{tag}.npz",
        chains=np.array(phys),
        rhat=rh,
        N_idx=idx,
        N_draw=Ns,
        params=PN,
    )

    summ = posterior_summary(x, rh, P.TRUE)
    summ.to_csv(out_dir / f"summary_{tag}.csv", index=False)
    vals, counts = np.unique(Ns, return_counts=True)
    pd.DataFrame(dict(N=vals, count=counts, probability=counts / len(Ns))).to_csv(
        out_dir / f"N_posterior_{tag}.csv", index=False
    )
    draws_table(phys).to_csv(out_dir / f"draws_{tag}.csv", index=False)

    print(f"elapsed {time.time() - t0:.0f}s; N posterior: {dict(zip(vals, counts, strict=True))}")
    for r in summ.itertuples():
        print(
            f"  {r.parameter:8s} true={r.true:7.3f} med={r.median:8.4f}"
            f" 90%=[{r.q05:.4f},{r.q95:.4f}]"
            f" mean={r.mean:.4f} sd={r.sd:.4f} Rhat={r.rhat:.3f}"
        )
    print(
        f"wrote {synthetic_dataset(tag)} and {out_dir}/{{chains,summary,N_posterior,draws}}_{tag}.*"
    )


if __name__ == "__main__":
    main()
