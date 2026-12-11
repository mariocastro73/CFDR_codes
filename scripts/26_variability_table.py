"""Table of the replicate n(t) fits per force protocol (SM variability table).

Reads the 30 replicate fits of scripts/23 (seeds 1..10 x constant / ramp / saturating) and
tabulates, per parameter, the median of the posterior medians, the number of datasets whose
90% credible interval contains the truth, and the mean interval width.

Only seeds <= --max-seed (default 10) are used: the coverage study (run_coverage_study.sh)
later adds constant-force seeds 11..30 to the same folder, which the paper table excludes.

Usage:
    uv run python scripts/26_variability_table.py [--max-seed 10]
Runtime: seconds.

Inputs: results/23_synthetic_protocols/chains_<proto>_s*.npz
Outputs (results/26_variability_table/):
    variability_table.tex  LaTeX tabular (median and coverage per protocol)
    variability_table.md   markdown version, plus CI widths
    variability_table.csv  per protocol x parameter: n_datasets, true, median of medians,
                           mean of means, n_covered, mean CI width (q95 - q05) and mean
                           log(q95/q05)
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
TEX = [
    r"$k_{\rm off}^0$",
    r"$\Delta x$",
    r"$k_{\rm on}^0$",
    r"$\Delta x_{\rm on}$",
    r"$\lambda_0$",
    r"$\lambda_1$",
    r"$\lambda_2$",
]
LAB = {"const": "constant", "ramp": "linear ramp", "sat": "saturating"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--max-seed", type=int, default=10, help="largest replicate seed used (10)")
    args = ap.parse_args()
    src = RESULTS / "23_synthetic_protocols"
    out_dir = results_dir(Path(__file__).stem)
    S = {}
    for p in LAB:
        R = []
        files = sorted(src.glob(f"chains_{p}_s*.npz"))
        for f in [
            f for f in files if int(re.search(r"_s(\d+)\.npz", f.name).group(1)) <= args.max_seed
        ]:
            a = np.vstack(np.load(f)["chains"])
            lo, med, hi = np.percentile(a, [5, 50, 95], 0)
            R.append((lo, med, hi, a.mean(0)))
        if not R:
            raise SystemExit(f"no replicate fits for '{p}': run scripts/23 {p} --seed 1..10 first")
        lo, med, hi, mu = (np.array([r[i] for r in R]) for i in range(4))
        S[p] = dict(
            n=len(R),
            cov=((lo <= TR) & (TR <= hi)).sum(0),
            med=np.median(med, 0),
            mu=mu.mean(0),
            w=(hi - lo).mean(0),
            wl=np.log(hi / lo).mean(0),
        )

    tex = [
        r"\begin{tabular}{l r" + " rr" * 3 + "}",
        r"\toprule",
        r" & & " + " & ".join(r"\multicolumn{2}{c}{" + LAB[p] + "}" for p in LAB) + r" \\",
        r" Parameter & True & Median & Cover. " + "& Median & Cover. " * 2 + r"\\",
        r"\midrule",
    ]
    md = [
        "| Parameter | True | "
        + " | ".join(f"{LAB[p]}: median (cov.)" for p in LAB)
        + " | 90% CI width (const/ramp/sat; log-ratio for koff0, kon0) |",
        "|---|---|---|---|---|---|",
    ]
    rows = []
    for j in range(7):
        c = " & ".join(f"{S[p]['med'][j]:.3g} & {S[p]['cov'][j]}/{S[p]['n']}" for p in LAB)
        tex.append(f"{TEX[j]} & {TR[j]:g} & {c} \\\\")
        widths = [S[p]["wl"][j] if PN[j] in ("koff0", "kon0") else S[p]["w"][j] for p in LAB]
        md.append(
            f"| {PN[j]} | {TR[j]:g} | "
            + " | ".join(f"{S[p]['med'][j]:.3g} ({S[p]['cov'][j]}/{S[p]['n']})" for p in LAB)
            + " | "
            + " / ".join(f"{w:.3g}" for w in widths)
            + " |"
        )
        for p in LAB:
            rows.append(
                dict(
                    protocol=p,
                    parameter=PN[j],
                    unit=UNITS[PN[j]],
                    true=TR[j],
                    n_datasets=S[p]["n"],
                    median_of_medians=S[p]["med"][j],
                    mean_of_means=S[p]["mu"][j],
                    n_covered=S[p]["cov"][j],
                    ci90_width=S[p]["w"][j],
                    ci90_log_width=S[p]["wl"][j],
                )
            )
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "variability_table.tex").write_text("\n".join(tex) + "\n")
    (out_dir / "variability_table.md").write_text("\n".join(md) + "\n")
    pd.DataFrame(rows).to_csv(out_dir / "variability_table.csv", index=False)
    print("\n".join(md))


if __name__ == "__main__":
    main()
