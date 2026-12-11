"""Numerical check of the SR -> CFDR(N=2) lumpability condition (SM appendix SR_vs_CFDR).

With k12 = 2 k11 and pn = 1/2 the 4-state sliding-rebinding chain (p11, p10, p01, p00) lumps
exactly to a 3-state birth-death chain in n = 2, 1, 0, so their survival curves coincide; with
pn = 0.3 they do not. Compares S(t) = 1 - P(p00 at t | p11 at 0) for both chains at a few times.
Rates (1/s, arbitrary test values): k1 = 0.7, k2 = 1.9, k11 = 0.4, k12 = 2 k11.

Usage:
    uv run python scripts/45_lumpability_check.py      (instantaneous)

Output: results/45_lumpability_check/survival.csv
    pn, time_s, survival_sr, survival_lumped, abs_diff
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm

from cfdr.paths import results_dir

K1, K2, K11 = 0.7, 1.9, 0.4
K12 = 2 * K11  # lumpability condition
TIMES = (0.5, 2, 7)


def sr_generator(pn, k12):
    """Row-convention generator Q[from, to] of the 4-state SR chain (p11, p10, p01, p00)."""
    Q = np.zeros((4, 4))

    def add(i, j, r):
        Q[i, j] += r
        Q[i, i] -= r

    add(0, 1, K2)
    add(1, 0, 2 * K11)
    add(1, 2, 2 * pn * K1)
    add(1, 3, 2 * (1 - pn) * K1)
    add(2, 0, k12)
    add(2, 3, K1)
    return Q


def lumped_generator():
    """Row-convention generator of the candidate 3-state chain n = 2, 1, 0."""
    Q = np.zeros((3, 3))

    def add(i, j, r):
        Q[i, j] += r
        Q[i, i] -= r

    add(0, 1, K2)
    add(1, 0, K12)
    add(1, 2, K1)
    return Q


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    QL = lumped_generator()
    rows = []
    for pn in (0.5, 0.3):
        pairs = []
        for t in TIMES:
            s4 = 1 - expm(sr_generator(pn, K12) * t)[0, 3]
            s3 = 1 - expm(QL * t)[0, 2]
            pairs.append((round(s4, 6), round(s3, 6)))
            rows.append(
                dict(pn=pn, time_s=t, survival_sr=s4, survival_lumped=s3, abs_diff=abs(s4 - s3))
            )
        print(pn, pairs)
    pd.DataFrame(rows).to_csv(results_dir(Path(__file__).stem) / "survival.csv", index=False)


if __name__ == "__main__":
    main()
