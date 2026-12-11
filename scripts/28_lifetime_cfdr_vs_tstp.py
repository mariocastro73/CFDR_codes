"""Lifetimes-only model cross-fit: CFDR vs two-state two-pathway (TSTP) on the same lifetimes.

Maximum-likelihood fits of CFDR (7 kinetic parameters, N profiled, k = 8) and TSTP (k = 9) to
the lifetimes of the synthetic datasets of scripts/23 (CFDR-generated) or scripts/30 `gen`
(SR-generated, tags `<proto>_sr<seed>`). The observable is the lifetime only, so this tests
whether lifetimes alone can tell the models apart (SM model-recovery table, with scripts 30, 42).
Each model: multi-start (seeds 1000 + k) two-stage Nelder-Mead.

Usage:
    OMP_NUM_THREADS=1 uv run python scripts/28_lifetime_cfdr_vs_tstp.py TAG [TAG ...] [--quick]
    (TAG = const | ramp | sat | const_s1 | ... | const_sr1 | ...)
Runtime: of the order of 10 min per dataset with the defaults (6 starts x 2 models, 12 processes).

Outputs (results/28_lifetime_cfdr_vs_tstp/):
    fit_<tag>.json  best fits, read by scripts/42_model_recovery_summary.py
    fit_<tag>.csv   one row per model: loglik, k, AIC, BIC, best parameters, start summary
    fits.csv        concatenation of all fit_*.csv in the folder
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from cfdr import crossfit as X
from cfdr.paths import results_dir

N_STARTS = 6
MAX_FEV = 2500
QUICK_STARTS, QUICK_FEV = 2, 300


def fit_job(args):
    return X.fit_lifetimes(*args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("tags", nargs="+", help="dataset tags (see cfdr.paths.synthetic_dataset)")
    ap.add_argument("--n-starts", type=int, default=None, help=f"starts per model ({N_STARTS})")
    ap.add_argument("--max-fev", type=int, default=None, help=f"maxfev per stage ({MAX_FEV})")
    ap.add_argument("--n-procs", type=int, default=None, help="pool size (default 2 * n-starts)")
    ap.add_argument(
        "--quick", action="store_true", help=f"{QUICK_STARTS} starts, maxfev {QUICK_FEV}"
    )
    a = ap.parse_args()
    n_starts = a.n_starts or (QUICK_STARTS if a.quick else N_STARTS)
    max_fev = a.max_fev or (QUICK_FEV if a.quick else MAX_FEV)
    out_dir = results_dir(Path(__file__).stem)

    for tag in a.tags:
        S, n = X.load_lifetimes(tag)
        jobs = [(m, tag, 1000 + k, max_fev) for m in ("cfdr", "tstp") for k in range(n_starts)]
        with Pool(a.n_procs or 2 * n_starts) as pool:
            R = pool.map(fit_job, jobs)
        out = X.summarise(R, ("cfdr", "tstp"), n_obs=n)
        X.dump_json(out, out_dir / f"fit_{tag}.json")
        rows = [
            X.csv_row(tag, "cfdr", out["cfdr"], n, {"N": X.best_N_lifetimes(out["cfdr"]["x"], S)}),
            X.csv_row(tag, "tstp", out["tstp"], n),
        ]
        pd.DataFrame(rows).to_csv(out_dir / f"fit_{tag}.csv", index=False)
        c, t = out["cfdr"], out["tstp"]
        print(
            f"{tag}: n={n}  CFDR ll={c['ll']:.2f} (AIC {c['aic']:.1f})  "
            f"TSTP ll={t['ll']:.2f} (AIC {t['aic']:.1f})  "
            f"dAIC(TSTP-CFDR)={t['aic'] - c['aic']:.1f}  "
            f"starts cfdr {c['starts']} tstp {t['starts']}",
            flush=True,
        )
    files = sorted(out_dir.glob("fit_*.csv"))
    pd.concat([pd.read_csv(f) for f in files]).to_csv(out_dir / "fits.csv", index=False)


if __name__ == "__main__":
    main()
