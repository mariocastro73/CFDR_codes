"""How often does the exact mean lifetime show slip -> catch -> slip under the paper's priors?

Paper result: reply point R4.2 (a slip-catch-slip shape of tau(F) is rare and shallow).
Draws from the configs/inference.yaml priors: koff0 ~ LogNormal(-2.3, 1), dx_off ~ U(0.01, 2),
kon0 ~ LogNormal(-4, 1.5), dx_on ~ U(0.01, 2), lambda0, lambda1 ~ HalfNormal(0.5),
lambda2 ~ U(0.001, 1); N ~ uniform 2..12. Initial contacts n0 = N ('nN') or uniform 1..N ('nU').
tau(F) is the exact mean first-passage time (cfdr.mfpt, batched over F = 0..60 pN, 241 points).
Shape = sequence of runs of sign(dtau), ignoring steps with |dtau|/tau < 1e-3; only the prefix of
the grid where tau >= 0.01 tau(0) is analysed (below that, round-off in the solve creates
spurious oscillations). Counts are reported for several minimum dip/rise thresholds.

Usage: uv run python scripts/43_slip_catch_slip_scan.py [--ndraw 20000] [--seed 1] [--quick]
Paper runs: seeds 1, 2, 3 with ndraw = 20000 (about 1 min each). --quick: ndraw = 2000.
Outputs (results/43_slip_catch_slip_scan/):
  counts_s<seed>.csv      init (nN or nU), ndraw, seed, n_valid, min_dip, min_rise,
                          n_slip_catch_slip
                          (min_dip = min_rise = -1: candidates of any depth)
  candidates_s<seed>.csv  init, dip, rise, N, n0, lambda1_per_s_per_pN (every -+- candidate)
  scan_s<seed>.txt        text summary
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr.mfpt import cfdr_generator, mean_first_passage
from cfdr.paths import results_dir

KBT = 4.114
FS = np.linspace(0, 60, 241)
THRESHOLDS = ((0, 0), (0.001, 0.01), (0.01, 0.01), (0.05, 0.05), (0.1, 0.1))


def tau_all(N, p):
    """Mean lifetime on the force grid for every n0: shape (len(FS), N)."""
    return mean_first_passage(cfdr_generator(FS, N, **p, kBT=KBT))


def shape(t):
    """Signs of the monotone runs of t, e.g. '-+-'."""
    r = np.diff(t) / t[:-1]
    s = np.sign(r) * (np.abs(r) > 1e-3)
    s = s[s != 0]
    if len(s) == 0:
        return ""
    return "".join("-+"[int(x > 0)] for x, y in zip(s, np.r_[0, s[:-1]], strict=True) if x != y)


def classify(t):
    """(shape, dip, rise), analysing only the prefix with tau >= 0.01 tau(0).

    dip: relative drop from tau(0) to the first minimum; rise: relative rise after it.
    """
    below = np.where(t < 0.01 * t[0])[0]
    t = t[: below[0]] if len(below) else t
    if len(t) < 3:
        return "flat", 0.0, 0.0
    sh = shape(t)
    if not sh.startswith("-+-"):
        return sh, 0.0, 0.0
    imin = int(np.argmin(t))
    i1 = int(np.argmin(t[: int(np.argmax(t[imin:])) + imin + 1]))
    dip = (t[0] - t[i1]) / t[0]
    rise = (t[i1:].max() - t[i1]) / t[i1]
    return "-+-", dip, rise


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ndraw", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="ndraw = 2000")
    a = ap.parse_args()
    ndraw, seed = (2000 if a.quick else a.ndraw), a.seed
    out_dir = results_dir(Path(__file__).stem)
    rng = np.random.default_rng(seed)
    res = {k: [] for k in ("nN", "nU")}
    for _ in range(ndraw):
        N = int(rng.integers(2, 13))
        p = dict(
            koff0=np.exp(rng.normal(-2.3, 1)),
            dx_off=rng.uniform(0.01, 2),
            kon0=np.exp(rng.normal(-4, 1.5)),
            dx_on=rng.uniform(0.01, 2),
            lambda0=abs(rng.normal(0, 0.5)),
            lambda1=abs(rng.normal(0, 0.5)),
            lambda2=rng.uniform(0.001, 1),
        )
        n0u = int(rng.integers(1, N + 1))
        try:
            T = tau_all(N, p)
        except np.linalg.LinAlgError:
            continue
        for key, n0 in (("nN", N), ("nU", n0u)):
            t = T[:, n0 - 1]
            if np.all(np.isfinite(t)) and np.all(t > 0):
                res[key].append(classify(t) + (N, n0, p["lambda1"]))
    out = [f"draws={ndraw} seed={seed}"]
    counts, cands = [], []
    for key in res:
        sh = [r for r in res[key] if r[0] == "-+-"]
        n = len(res[key])
        counts.append((key, ndraw, seed, n, -1, -1, len(sh)))
        parts = []
        for dmin, rmin in THRESHOLDS:
            c = sum(1 for r in sh if r[1] >= dmin and r[2] >= rmin)
            counts.append((key, ndraw, seed, n, dmin, rmin, c))
            parts.append(f"dip>={dmin:g} & rise>={rmin:g}: {c}")
        out.append(f"{key}: valid={n}; candidate -+- (any depth): {len(sh)}; " + "; ".join(parts))
        out.append(
            "   candidates (dip/rise/N/n0): "
            + ", ".join(f"{r[1]:.3f}/{r[2]:.3f}/{r[3]}/{r[4]}" for r in sh)
        )
        cands += [(key, r[1], r[2], r[3], r[4], r[5]) for r in sh]
    cols = ["init", "ndraw", "seed", "n_valid", "min_dip", "min_rise", "n_slip_catch_slip"]
    pd.DataFrame(counts, columns=cols).to_csv(out_dir / f"counts_s{seed}.csv", index=False)
    cols = ["init", "dip", "rise", "N", "n0", "lambda1_per_s_per_pN"]
    pd.DataFrame(cands, columns=cols).to_csv(out_dir / f"candidates_s{seed}.csv", index=False)
    (out_dir / f"scan_s{seed}.txt").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
