"""Validity of the Kramers (single-barrier) reduction versus the timescale ratio R(F).

Paper result: reply point R1.4 (when does the Bell/Kramers rate used for each contact hold?).

Test system: overdamped 1-D diffusion of s = position/L in U(s) = dE0 (3 s^2 - 2 s^3) - f s,
f = F L / kBT, L = 0.5 nm (minimum near s = 0, barrier top near s = 1 at F = 0).
- tau_exact: exact mean first-passage time (Gardiner double integral) from the minimum to
  s = 3, reflecting wall at s = -1.5.
- R = tau_relax / tau_exact with tau_relax = 1/omega, omega = 6 dE0 D / L^2 (curvature at the
  F = 0 minimum; kept fixed at its F = 0 value, the paper's attempt frequency).
- Kramers: tau_K = 2 pi exp(dU) / (D/L^2 sqrt(U''(min) |U''(max)|)).
- Bell: tau_B = tau_K(F=0) exp(-F L / kBT).
Scanned: dE0 in {5, 10, 15} kBT, omega in {1e10, 1e12} s^-1, F = 0..200 pN (step 5) until the
barrier vanishes (f >= 1.45 dE0).

Usage: uv run python scripts/38_kramers_validity.py      (deterministic, a few seconds)
Outputs (results/38_kramers_validity/):
  kramers_validity.csv   one row per (dE0, omega, F): dE0_kBT, omega_per_s, force_pN, R,
                         tau_exact_over_kramers, tau_exact_over_bell
  kramers_validity.txt   text table (every 4th force) and the force where R first exceeds 0.1
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr.paths import results_dir

KBT = 4.114  # pN nm
L = 0.5  # nm


def mfpt(dE0, f, D, n=40001):
    """Exact MFPT from the potential minimum to s = 3 (reflecting at s = -1.5), seconds."""
    s = np.linspace(-1.5, 3.0, n)
    U = dE0 * (3 * s**2 - 2 * s**3) - f * s
    # I1(y) = int_{-1.5}^{y} exp(-U), shifted by min(U) to avoid overflow.
    I1 = np.concatenate(
        [
            [0],
            np.cumsum(
                0.5 * (np.exp(-(U[1:] - U.min())) + np.exp(-(U[:-1] - U.min()))) * np.diff(s)
            ),
        ]
    )
    integrand = np.exp(U - U.min() * 0) * I1 * np.exp(-U.min()) * 1.0
    well = (s > -0.5) & (s < 0.5)
    i0 = np.argmin(np.abs(s - s[well][np.argmin(U[well])]))
    return np.trapezoid(integrand[i0:], s[i0:]) * L**2 / D, s, U


def run(dE0, omega, Fs):
    """Rows (F, R, tau_exact/tau_K, tau_exact/tau_B) along the force grid."""
    D = omega * L**2 / (6 * dE0)  # nm^2/s, from omega = D U''(0) / L^2 with U''(0) = 6 dE0
    rows = []
    t0 = None
    for F in Fs:
        f = F * L / KBT
        if f >= 1.45 * dE0:  # barrier (almost) gone: Kramers is meaningless
            break
        tau, s, U = mfpt(dE0, f, D)
        well = (s > -0.5) & (s < 0.5)
        smin = s[well][np.argmin(U[well])]
        top = (s > 0.2) & (s < 2.0)
        sb = s[top][np.argmax(U[top])]
        Upp_min = dE0 * (6 - 12 * smin)
        Upp_max = abs(dE0 * (6 - 12 * sb))
        dU = (dE0 * (3 * sb**2 - 2 * sb**3) - f * sb) - (
            dE0 * (3 * smin**2 - 2 * smin**3) - f * smin
        )
        tauK = 2 * np.pi * np.exp(dU) / (D / L**2 * np.sqrt(Upp_min * Upp_max))
        if t0 is None:
            t0 = tauK
        tauB = t0 * np.exp(-F * L / KBT)
        rows.append((F, 1.0 / omega / tau, tau / tauK, tau / tauB))
    return rows


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    out_dir = results_dir(Path(__file__).stem)
    Fs = np.arange(0, 200.1, 5)
    out = [
        "dE0(kBT) omega(1/s) F(pN)  R=1/(omega*tau_exact)  "
        "tau_exact/tau_Kramers  tau_exact/tau_Bell"
    ]
    records = []
    for dE0 in (5, 10, 15):
        for omega in (1e10, 1e12):
            rows = run(dE0, omega, Fs)
            for r in rows[::4]:
                out.append(
                    f"{dE0:4d} {omega:8.0e} {r[0]:6.0f} {r[1]:10.2e} {r[2]:8.3f} {r[3]:8.3f}"
                )
            records += [(dE0, omega) + r for r in rows]
            Fc = next((r[0] for r in rows if r[1] > 0.1), None)
            out.append(
                f"  -> F where R>0.1: {Fc}; analytic F_c=F_b(dE0+ln0.1)="
                f"{KBT / L * (dE0 + np.log(0.1)):.0f} pN (x=L)"
            )
    cols = [
        "dE0_kBT",
        "omega_per_s",
        "force_pN",
        "R",
        "tau_exact_over_kramers",
        "tau_exact_over_bell",
    ]
    pd.DataFrame(records, columns=cols).to_csv(out_dir / "kramers_validity.csv", index=False)
    (out_dir / "kramers_validity.txt").write_text("\n".join(out))
    print("\n".join(out[:60]))


if __name__ == "__main__":
    main()
