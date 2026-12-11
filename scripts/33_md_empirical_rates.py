"""Model-free birth and death rates of the MD contact count n, by n and force bin.

rate(n, F bin) = (number of jumps n -> n -/+ 1) / (time spent at n), with exact Poisson 90% CIs,
using the frames before the first n = 0. F(t) comes from the parametric fits of cfdr.md_data
(slip: linear ramp; catch: saturating). Cells with fewer than 5 frames are skipped.
Paper: SM section "CFDR applied to contact counts from published MD movies" (empirical rates).

Usage: uv run python scripts/33_md_empirical_rates.py   (deterministic, a few seconds)
Outputs (results/33_md_empirical_rates/):
  rates.csv       case, force_kind, force bin, n, time at n, deaths and births with rates and
                  90% CIs (1/ns).
  force_fits.csv  case, force_kind, parameter, value of the force fit used (pN, ns units).
"""

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import chi2

from cfdr import md_data as M
from cfdr.paths import results_dir

CASES = (("catch", "sat", [0, 80, 200]), ("slip", "ramp", [0, 90, 110, 200]))  # force bins, pN


def ci(k, T):
    """Exact 90% Poisson CI of a rate from k events in time T."""
    lo = 0 if k == 0 else chi2.ppf(0.05, 2 * k) / 2 / T
    hi = chi2.ppf(0.95, 2 * k + 2) / 2 / T
    return lo, hi


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    out_dir = results_dir(Path(__file__).stem)
    rows, fits = [], []
    for case, kind, edges in CASES:
        D = M.load(case)
        Ff, pr = M.force_model(D, kind)
        n = D["n"]
        F = M.step_forces(D, Ff)
        dt = D["dt"]
        fits += [
            dict(case=case, force_kind=kind, parameter=k, value=float(v))
            for k, v in pr.items()
            if k != "kind"
        ]
        fit_txt = {k: round(float(v), 3) for k, v in pr.items() if k != "kind"}
        print(
            f"\n== {case} ({kind} fit {fit_txt}); {len(n) - 1} steps of {dt * 1e3:.2f} ps; "
            f"F range {F.min():.0f}-{F.max():.0f} pN"
        )
        print(
            f"{'F bin':>10} {'n':>2} {'time ns':>8} {'deaths':>6} {'d/ns [90%CI]':>20} "
            f"{'births':>6} {'b/ns [90%CI]':>20}"
        )
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            m = (F >= a) & (F < b)
            for k in range(1, 8):
                s = m & (n[:-1] == k)
                T = s.sum() * dt
                if s.sum() < 5:
                    continue
                dn = int((n[1:][s] < k).sum())
                up = int((n[1:][s] > k).sum())
                l1, h1 = ci(dn, T)
                l2, h2 = ci(up, T)
                print(
                    f"{a:>4}-{b:<5} {k:>2} {T:8.3f} {dn:6d} {dn / T:7.1f} [{l1:5.1f},{h1:6.1f}] "
                    f"{up:6d} {up / T:7.1f} [{l2:5.1f},{h2:6.1f}]"
                )
                rows.append(
                    dict(
                        case=case,
                        force_kind=kind,
                        force_lo_pN=a,
                        force_hi_pN=b,
                        n=k,
                        time_ns=T,
                        deaths=dn,
                        death_rate_per_ns=dn / T,
                        death_q05_per_ns=l1,
                        death_q95_per_ns=h1,
                        births=up,
                        birth_rate_per_ns=up / T,
                        birth_q05_per_ns=l2,
                        birth_q95_per_ns=h2,
                    )
                )
    pd.DataFrame(rows).to_csv(out_dir / "rates.csv", index=False)
    pd.DataFrame(fits).to_csv(out_dir / "force_fits.csv", index=False)


if __name__ == "__main__":
    main()
