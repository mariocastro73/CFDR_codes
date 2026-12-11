"""Lifetime maximum of the exact finite-N mean lifetime versus the initial number of contacts n0.

Paper result: reply point R3.3 (the catch maximum persists for every n0, paper parameters,
N = 5, lambda0 = 0). tau(F) is the exact mean first-passage time of the absorbing chain
(cfdr.mfpt) on F = 0..30 pN (3001 points).

Usage: uv run python scripts/39_n0_dependence.py      (deterministic, ~1 s)
Outputs (results/39_n0_dependence/):
  tau_curves.csv   n0, force_pN, lifetime_s (full tau(F) curve for every n0)
  maxima.csv       n0, force_max_pN, lifetime_max_s, lifetime_F0_s, ratio (= tau*/tau(0))
  n0_dependence.txt  text version of maxima.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr.mfpt import mean_lifetime
from cfdr.paths import results_dir

N = 5
KBT = 4.114
PARAMS = dict(koff0=0.1, dx_off=0.5, kon0=0.02, dx_on=0.2, lambda0=0, lambda1=0.08, lambda2=0.08)


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    out_dir = results_dir(Path(__file__).stem)
    Fs = np.linspace(0, 30, 3001)
    T = np.array([mean_lifetime(F, N, kBT=KBT, **PARAMS) for F in Fs])  # (n_F, N), column n0-1
    out = ["n0  F*(pN)  tau*(s)  tau(0)(s)  ratio"]
    maxima = []
    for n in range(1, N + 1):
        i = T[:, n - 1].argmax()
        t_max, t0 = T[i, n - 1], T[0, n - 1]
        out.append(f"{n}  {Fs[i]:.2f}  {t_max:.2f}  {t0:.2f}  {t_max / t0:.2f}")
        maxima.append((n, Fs[i], t_max, t0, t_max / t0))
    curves = pd.DataFrame(
        {
            "n0": np.repeat(np.arange(1, N + 1), len(Fs)),
            "force_pN": np.tile(Fs, N),
            "lifetime_s": T.T.ravel(),
        }
    )
    curves.to_csv(out_dir / "tau_curves.csv", index=False)
    cols = ["n0", "force_max_pN", "lifetime_max_s", "lifetime_F0_s", "ratio"]
    pd.DataFrame(maxima, columns=cols).to_csv(out_dir / "maxima.csv", index=False)
    (out_dir / "n0_dependence.txt").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
