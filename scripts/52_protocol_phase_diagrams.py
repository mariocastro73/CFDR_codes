"""Catch/slip phase of CFDR parameters under constant, saturating and ramp force.

Same 15 parameter pairs, sweep ranges and defaults as 07_phase_diagrams.py. A parameter set is
catch when the protocol observable exceeds 1.01 x tau_m(0) somewhere on the protocol design
(cfdr.phase_protocol): tau_m(F), F = 0.5..60 pN (const); exact mean absorption time under
F_inf (1 - exp(-t / 3 s)), F_inf = 2..60 pN (sat); exact mean absorption time under F = k t,
k = 9 rates geometric in 0.03..10 pN/s (ramp).

Usage:
    OMP_NUM_THREADS=1 uv run python scripts/52_protocol_phase_diagrams.py [--n-procs 24] [--quick]
Runtime: --quick (4 x 4 grids) a few minutes; default 30 x 30 grids about 1.5 h on 24 processes.

Outputs (results/52_protocol_phase_diagrams/):
    phase_<proto>.csv       x_param, y_param, x_value, y_value, catch (0/1), per protocol
    summary_fractions.csv   per pair: catch fraction per protocol and agreement with const
"""

import argparse
import importlib.util
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr.paths import ROOT, results_dir
from cfdr.phase_protocol import is_catch

_spec = importlib.util.spec_from_file_location("p07", ROOT / "scripts" / "07_phase_diagrams.py")
p07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p07)

GRIDS = {
    "const": np.arange(0.5, 60.01, 0.5),
    "sat": np.arange(2.0, 60.01, 2.0),
    "ramp": np.geomspace(0.03, 10, 9),
}


def point(args):
    proto, xkey, ykey, xv, yv = args
    p = dict(p07.DEFAULTS)
    p[xkey] = xv
    p[ykey] = yv
    p["N"] = int(round(p["N"]))
    return is_catch(proto, p, GRIDS[proto])[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-procs", type=int, default=24)
    parser.add_argument("--quick", action="store_true", help="4 x 4 grids instead of 30 x 30.")
    args = parser.parse_args()
    n = 4 if args.quick else 30
    out = results_dir(Path(__file__).stem)

    tables = {proto: [] for proto in GRIDS}
    rows = []
    with Pool(args.n_procs) as pool:
        for xkey, ykey in p07.PAIRS:
            xs, ys = p07._axis(xkey, n), p07._axis(ykey, n)
            X, Y = np.meshgrid(xs, ys)
            Z = {}
            for proto in GRIDS:
                jobs = [
                    (proto, xkey, ykey, x, y) for x, y in zip(X.ravel(), Y.ravel(), strict=True)
                ]
                Z[proto] = np.array(pool.map(point, jobs, chunksize=4), dtype=int)
                tables[proto].append(
                    pd.DataFrame(
                        {
                            "x_param": xkey,
                            "y_param": ykey,
                            "x_value": X.ravel(),
                            "y_value": Y.ravel(),
                            "catch": Z[proto],
                        }
                    )
                )
            rows.append(
                {
                    "x_param": xkey,
                    "y_param": ykey,
                    **{f"catch_fraction_{k}": Z[k].mean() for k in GRIDS},
                    "agree_sat": (Z["sat"] == Z["const"]).mean(),
                    "agree_ramp": (Z["ramp"] == Z["const"]).mean(),
                }
            )
            print(
                f"{xkey} x {ykey}: " + " ".join(f"{k} {Z[k].mean():.2f}" for k in GRIDS), flush=True
            )
    for proto, parts in tables.items():
        pd.concat(parts, ignore_index=True).to_csv(out / f"phase_{proto}.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "summary_fractions.csv", index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
