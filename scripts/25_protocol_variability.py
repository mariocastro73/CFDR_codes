"""Variability of the n(t) fits across independent synthetic datasets, per force protocol.

Reads the replicate fits of scripts/23 (seeds 1..10, tags <proto>_s<seed>) for the constant,
ramp and saturating protocols and reports, per parameter, the bias, the spread of the
posterior medians, the 90% credible-interval coverage and width, R-hat and P(N = 5).

Usage:
    uv run python scripts/25_protocol_variability.py
Runtime: seconds.

Inputs: results/23_synthetic_protocols/chains_<proto>_s*.npz
Outputs (results/25_protocol_variability/):
    variability.csv  per protocol x parameter: n_datasets, true, median of medians, relative
                     bias of the mean, relative sd, min/max of medians, 90% CI coverage, mean
                     CI width (log(q95/q05) for koff0 and kon0, q95 - q05 otherwise), max R-hat
                     and mean/min P(N = 5) over datasets
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr.paths import RESULTS, results_dir
from cfdr.ramp import PN
from cfdr.ramp_inference import TRUE, UNITS

TR = np.array([TRUE[k] for k in PN])
LOG_WIDTH = ("koff0", "kon0")


def main():
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    ).parse_args()
    src = RESULTS / "23_synthetic_protocols"
    out_dir = results_dir(Path(__file__).stem)
    rows = []
    for proto in ("const", "ramp", "sat"):
        R = []
        for f in sorted(src.glob(f"chains_{proto}_s*.npz")):
            z = np.load(f)
            a = np.vstack(z["chains"])
            lo, med, hi = np.percentile(a, [5, 50, 95], 0)
            R.append(
                dict(
                    lo=lo,
                    med=med,
                    hi=hi,
                    mean=a.mean(0),
                    sd=a.std(0),
                    rhat=z["rhat"],
                    N5=float((z["N_draw"] == 5).mean()),
                )
            )
        if not R:
            continue

        def g(k, R=R):
            return np.array([r[k] for r in R])

        lo, hi, med, mean, sd = g("lo"), g("hi"), g("med"), g("mean"), g("sd")
        cov = ((lo <= TR) & (TR <= hi)).mean(0)
        print(
            f"\n== {proto}: datasets={len(R)}  max Rhat={g('rhat').max():.3f}"
            f"  P(N=5) mean={g('N5').mean():.3f} min={g('N5').min():.3f}"
        )
        print(
            "param    true   median(med)  rel.bias(mean)  rel.sd"
            "   [min..max of med]   cov90  width(90%CI)"
        )
        for j, k in enumerate(PN):
            w = np.log(hi[:, j] / lo[:, j]) if k in LOG_WIDTH else hi[:, j] - lo[:, j]
            rb = (mean[:, j].mean() - TR[j]) / TR[j] if TR[j] else np.nan
            rs = sd[:, j].mean() / max(abs(mean[:, j].mean()), 1e-9)
            print(
                f"{k:8s} {TR[j]:6.3f} {np.median(med[:, j]):10.4f} {rb:13.2f} {rs:9.2f}"
                f"   [{med[:, j].min():.4f}..{med[:, j].max():.4f}]  {cov[j]:5.2f}  {w.mean():8.3f}"
                + ("(log)" if k in LOG_WIDTH else "")
            )
            rows.append(
                dict(
                    protocol=proto,
                    parameter=k,
                    unit=UNITS[k],
                    true=TR[j],
                    n_datasets=len(R),
                    median_of_medians=np.median(med[:, j]),
                    rel_bias_of_mean=rb,
                    rel_sd=rs,
                    min_median=med[:, j].min(),
                    max_median=med[:, j].max(),
                    coverage90=cov[j],
                    ci90_width=w.mean(),
                    ci90_width_is_log_ratio=k in LOG_WIDTH,
                    max_rhat=g("rhat").max(),
                    p_N5_mean=g("N5").mean(),
                    p_N5_min=g("N5").min(),
                )
            )
    pd.DataFrame(rows).to_csv(out_dir / "variability.csv", index=False)
    print(f"\nwrote {out_dir}/variability.csv")


if __name__ == "__main__":
    main()
