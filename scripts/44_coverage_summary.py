"""Coverage study of the paper design (constant force, 90 trajectories): n(t) vs lifetimes only.

Per parameter: number of datasets whose 90% credible interval contains the truth, median
relative bias of the posterior median and median relative CI width (q95 - q05)/truth.
Compares the n(t) fits of scripts/23 with the lifetimes-only fits of scripts/27 on the same
seeds (reply to referee R2.4); all fits, and converged fits (max R-hat < 1.1) only.

Usage:
    uv run python scripts/44_coverage_summary.py
Runtime: seconds. Full input set: scripts/run_coverage_study.sh.

Inputs: results/23_synthetic_protocols/chains_const_s*.npz,
        results/27_lifetimes_only_fit/chains_const_s*.npz
Outputs (results/44_coverage_summary/):
    coverage.txt  the printed table
    coverage.csv  per observable x subset x parameter: n_datasets, true, n_covered, median
                  relative bias, median relative CI width (nan where the truth is 0)
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr.paths import RESULTS, results_dir
from cfdr.ramp import PN
from cfdr.ramp_inference import TRUE, UNITS

TR = np.array([TRUE[k] for k in PN])
SOURCES = (("n(t)", "23_synthetic_protocols"), ("lifetimes", "27_lifetimes_only_fit"))


def main():
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    ).parse_args()
    out_dir = results_dir(Path(__file__).stem)
    D = {}
    for kind, folder in SOURCES:
        for f in (RESULTS / folder).glob("chains_const_s*.npz"):
            s = int(re.search(r"s(\d+)\.npz", f.name).group(1))
            z = np.load(f)
            a = np.vstack(z["chains"])
            D.setdefault(kind, {})[s] = (np.percentile(a, [5, 50, 95], 0), float(np.max(z["rhat"])))
    common = sorted(set(D["n(t)"]) & set(D["lifetimes"]))
    truth = dict(zip(PN, TR, strict=True))
    out = [f"seeds with both fits: {len(common)} ({common[0]}..{common[-1]}); truth {truth}"]
    rows = []
    for kind in D:
        for lab, sel in (("all", common), ("Rhat<1.1", [s for s in common if D[kind][s][1] < 1.1])):
            if not sel:
                continue
            Q = np.array([D[kind][s][0] for s in sel])
            lo, med, hi = Q[:, 0], Q[:, 1], Q[:, 2]
            cov = ((lo <= TR) & (TR <= hi)).sum(0)
            out.append(f"\n{kind} [{lab}] n={len(sel)}")
            out.append(f"{'param':8s} cover90  medbias%  median(hi-lo)/truth")
            for i, p in enumerate(PN):
                if TR[i] == 0:
                    bias = width = np.nan
                    bias_s, width_s = "   n/a", "   n/a"
                else:
                    bias = 100 * np.median((med[:, i] - TR[i]) / TR[i])
                    width = np.median((hi[:, i] - lo[:, i]) / TR[i])
                    bias_s, width_s = f"{bias:7.0f}", f"{width:6.2f}"
                out.append(f"{p:8s} {cov[i]:3d}/{len(sel):<3d} {bias_s}  {width_s}")
                rows.append(
                    dict(
                        observable=kind,
                        subset="all" if lab == "all" else "converged",
                        parameter=p,
                        unit=UNITS[p],
                        true=TR[i],
                        n_datasets=len(sel),
                        n_covered=cov[i],
                        median_rel_bias_pct=bias,
                        median_rel_ci90_width=width,
                    )
                )
    (out_dir / "coverage.txt").write_text("\n".join(out))
    pd.DataFrame(rows).to_csv(out_dir / "coverage.csv", index=False)
    print("\n".join(out))


if __name__ == "__main__":
    main()
