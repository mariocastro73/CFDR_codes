"""Catch/slip phase diagrams of the CFDR model over 15 parameter pairs (SM Section S6).

For each pair of parameters (all others at the catch-regime values of the paper)
a 50 x 50 grid is classified as catch or slip. Criterion: the exact mean lifetime
tau_m(F) of the absorbing chain, started from m = min(5, N) contacts, exceeds
tau_m(0) by more than 1% somewhere on 0 < F <= 60 pN (121 forces, step 0.5 pN).
The slope d tau/dF at F = 0 is not used because it is blind to lambda2 at first order.
N is swept over the integers 2..12 instead of 50 values.

Usage:
    OMP_NUM_THREADS=1 uv run python scripts/07_phase_diagrams.py [--quick] [--n-procs 6]

Runtime: about 2-3 min per pair on one core (all 15 pairs: several minutes with
--n-procs 6); --quick (10 x 10 grids) takes a few seconds.

Outputs (results/07_phase_diagrams/):
    phase_diagrams.csv   x_param, y_param, x_value, y_value, catch (1 = catch, 0 = slip)
    catch_fractions.csv  x_param, y_param, n_x, n_y, catch_fraction
Parameter values are in the units of the model (1/s, 1/(s pN), 1/pN; N dimensionless).
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr.paths import results_dir
from cfdr.rates import birth_rate, death_rate

# Catch-regime values (paper table of simulation parameters); m = initial state.
DEFAULTS = dict(
    koff0=0.1,
    dx_off=0.5,
    kon0=0.02,
    dx_on=0.2,
    lambda0=0.0,
    lambda1=0.08,
    lambda2=0.08,
    kBT=4.114,
    N=5,
    m=5,
)

# Sweep range of each parameter.
RANGES = {
    "koff0": (0.01, 1.0),
    "kon0": (0.0, 0.5),
    "lambda0": (0.0, 1.0),
    "lambda1": (0.0, 0.3),
    "lambda2": (0.001, 1.0),
    "N": (2, 12),
}

# The 15 (x, y) pairs shown in the SM.
PAIRS = [
    ("koff0", "kon0"),
    ("koff0", "lambda0"),
    ("koff0", "lambda1"),
    ("koff0", "lambda2"),
    ("koff0", "N"),
    ("kon0", "lambda0"),
    ("kon0", "lambda1"),
    ("kon0", "lambda2"),
    ("kon0", "N"),
    ("lambda0", "lambda1"),
    ("lambda0", "lambda2"),
    ("lambda0", "N"),
    ("lambda1", "lambda2"),
    ("lambda1", "N"),
    ("lambda2", "N"),
]

FGRID = np.linspace(0.0, 60.0, 121)


def tau_m(F, p):
    """Mean first-passage time to n = 0 from n = m: tau = -A^{-1} 1 on the transient states."""
    N = int(p["N"])
    A = np.zeros((N, N))  # transient states 1..N -> indices 0..N-1
    for n in range(1, N + 1):
        d = float(death_rate(n, F, N, p["koff0"], p["dx_off"], p["kBT"]))
        b = float(
            birth_rate(
                n, F, N, p["kon0"], p["dx_on"], p["kBT"], p["lambda0"], p["lambda1"], p["lambda2"]
            )
        )
        i = n - 1
        A[i, i] = -(d + b)
        if n < N:
            A[i, i + 1] = b
        if n >= 2:
            A[i, i - 1] = d  # from n = 1 the death goes to the absorbing state
    tau = np.linalg.solve(A, -np.ones(N))
    return tau[int(p["m"]) - 1]


def is_catch(p, tol=0.01):
    p = dict(p, m=min(int(p["m"]), int(p["N"])))
    t = np.array([tau_m(F, p) for F in FGRID])
    return t[1:].max() > (1 + tol) * t[0]


def _axis(key, n):
    lo, hi = RANGES[key]
    if key == "N":
        return np.arange(int(lo), int(hi) + 1, dtype=float)
    return np.linspace(lo, hi, n)


def make_grid(xkey, ykey, nx=50, ny=50):
    """Catch (1) / slip (0) indicator Z[j, i] at (xs[i], ys[j])."""
    xs, ys = _axis(xkey, nx), _axis(ykey, ny)
    Z = np.zeros((len(ys), len(xs)))
    for j, yv in enumerate(ys):
        for i, xv in enumerate(xs):
            p = dict(DEFAULTS)
            p[xkey] = xv
            p[ykey] = yv
            p["N"] = int(round(p["N"]))
            Z[j, i] = 1.0 if is_catch(p) else 0.0
    return xs, ys, Z


def pair_table(args):
    xkey, ykey, n = args
    xs, ys, Z = make_grid(xkey, ykey, n, n)
    X, Y = np.meshgrid(xs, ys)
    return pd.DataFrame(
        {
            "x_param": xkey,
            "y_param": ykey,
            "x_value": X.ravel(),
            "y_value": Y.ravel(),
            "catch": Z.ravel().astype(int),
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="10 x 10 grids instead of 50 x 50.")
    parser.add_argument("--n-procs", type=int, default=1, help="Pairs computed in parallel.")
    args = parser.parse_args()
    n = 10 if args.quick else 50

    # Sanity check: the default parameters are catch, and without lambda1 slip.
    assert is_catch(DEFAULTS) and not is_catch(dict(DEFAULTS, lambda1=0.0))

    jobs = [(x, y, n) for x, y in PAIRS]
    if args.n_procs > 1:
        with Pool(args.n_procs) as pool:
            tables = pool.map(pair_table, jobs)
    else:
        tables = [pair_table(j) for j in jobs]

    grid = pd.concat(tables, ignore_index=True)
    fractions = (
        grid.groupby(["x_param", "y_param"], sort=False)
        .agg(
            n_x=("x_value", "nunique"),
            n_y=("y_value", "nunique"),
            catch_fraction=("catch", "mean"),
        )
        .reset_index()
    )
    outdir = results_dir(Path(__file__).stem)
    grid.to_csv(outdir / "phase_diagrams.csv", index=False)
    fractions.to_csv(outdir / "catch_fractions.csv", index=False)
    print(fractions.to_string(index=False))
    print(f"[output] {outdir}/")


if __name__ == "__main__":
    main()
