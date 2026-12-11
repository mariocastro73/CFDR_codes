"""Sensitivity of the lifetime maximum to the functional form of lambda(F).

Paper result: reply point on the choice of lambda(F) (the catch maximum does not hinge on the
(lambda1 F) exp(-lambda2 F) form). Exact mean lifetime of the absorbing chain (cfdr.mfpt),
N = 5, n0 = 5, paper parameters koff0 = 0.1, dx_off = 0.5, kon0 = 0.02, dx_on = 0.2; the
standard rebinding is kept and lambda(F) is replaced by each form below.
(A) Fit each 2-parameter form to the reference tau(F) on 0..40 pN (log residuals, every 4th of
    161 forces) -> max relative deviation, F*, tau*/tau(0).
(B) 12 x 12 log grid of the 2 parameters within the bounds -> fraction of catch curves
    (tau* > 1.05 tau(0) with F* > 0, 81 forces) and the 5-95 % range of F*.

Usage: uv run python scripts/46_lambda_form_sensitivity.py      (deterministic, ~10 s)
Outputs (results/46_lambda_form_sensitivity/):
  fitted_forms.csv    form, param_a, param_b, max_rel_dev, force_max_pN, lifetime_max_s, ratio
  catch_fractions.csv form, n_grid, frac_catch, force_max_q05_pN, force_max_q95_pN
  tau_curves.csv      curve (reference or fitted form), force_pN, lifetime_s  (161 forces)
  lambda_forms.txt    text version
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from cfdr.mfpt import mean_first_passage, tridiagonal_generator
from cfdr.paths import results_dir
from cfdr.rates import death_rate, standard_birth_rate

N, KBT = 5, 4.114
K0, DX, KON, DXON = 0.1, 0.5, 0.02, 0.2
FS = np.linspace(0, 40, 161)
REF = "reference  (l1 F) exp(-l2 F)"
# name: (lambda(F, a, b), starting point of the fit, bounds of (a, b))
FORMS = {
    REF: (lambda F, a, b: a * F * np.exp(-b * F), (0.08, 0.08), [(1e-3, 0.5), (1e-3, 0.5)]),
    "exponential l0 exp(aF)": (
        lambda F, a, b: a * np.exp(b * F),
        (0.01, 0.1),
        [(1e-4, 0.1), (1e-3, 0.3)],
    ),
    "saturating lmax(1-exp(-bF))": (
        lambda F, a, b: a * (1 - np.exp(-b * F)),
        (0.1, 0.2),
        [(1e-3, 0.5), (1e-2, 2)],
    ),
    "geometry l0[1+cos(p0 exp(-F/Fc))]": (
        lambda F, a, b: a * (1 + np.cos(np.pi * 0.9 * np.exp(-F / b))),
        (0.01, 10),
        [(1e-3, 0.2), (1, 50)],
    ),
}


def tau(lam, F):
    """Mean lifetime from n0 = N at each force, with lambda(F) given by the callable lam."""
    out = []
    for f in F:
        death = [float(death_rate(n, f, N, K0, DX, KBT)) for n in range(1, N + 1)]
        birth = [
            float(standard_birth_rate(n, f, N, KON, DXON, KBT)) + float(lam(f)) if n < N else 0.0
            for n in range(1, N + 1)
        ]
        out.append(mean_first_passage(tridiagonal_generator(death, birth))[N - 1])
    return np.array(out)


def summ(T, Fs=FS):
    i = T.argmax()
    return Fs[i], T[i], T[i] / T[0]


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    out_dir = results_dir(Path(__file__).stem)
    ref_f = FORMS[REF][0]
    Tref = tau(lambda f: ref_f(f, 0.08, 0.08), FS)
    out = ["(A) fit to reference tau(F) on 0-40 pN; N=5, n0=5"]
    out.append(f"{'form':38s} params          maxrel.dev  F*(pN)  tau*(s)  tau*/tau(0)")
    fitted, curves = (
        [],
        [("reference_lambda1=0.08_lambda2=0.08", F, t) for F, t in zip(FS, Tref, strict=True)],
    )
    for name, (f, p0, bd) in FORMS.items():
        r = least_squares(
            lambda q, f=f: np.log(tau(lambda x: f(x, q[0], q[1]), FS[::4])) - np.log(Tref[::4]),
            p0,
            bounds=list(zip(*bd, strict=True)),
        )
        T = tau(lambda x, f=f, r=r: f(x, *r.x), FS)
        fs, ts, ra = summ(T)
        dev = np.max(np.abs(T / Tref - 1))
        out.append(
            f"{name:38s} ({r.x[0]:.3g},{r.x[1]:.3g})  {dev:9.3f}  {fs:6.2f}  {ts:7.2f}  {ra:6.2f}"
        )
        fitted.append((name, r.x[0], r.x[1], dev, fs, ts, ra))
        curves += [(name, F, t) for F, t in zip(FS, T, strict=True)]
    out.append(
        "\n(B) 2-parameter log-grid 12x12 over the bounds; catch = tau*>1.05 tau(0) with F*>0"
    )
    out.append(f"{'form':38s} frac.catch  F* 5-95% (pN)")
    fractions = []
    for name, (f, _p0, bd) in FORMS.items():
        G = [np.geomspace(*b, 12) for b in bd]
        fst = []
        n = 0
        for a in G[0]:
            for b in G[1]:
                T = tau(lambda x, a=a, b=b, f=f: f(x, a, b), FS[::2])
                i = T.argmax()
                n += 1
                if i > 0 and T[i] > 1.05 * T[0]:
                    fst.append(FS[::2][i])
        q = np.percentile(fst, [5, 95]) if fst else (np.nan, np.nan)
        out.append(f"{name:38s} {len(fst) / n:9.2f}   {q[0]:.1f}-{q[1]:.1f}")
        fractions.append((name, n, len(fst) / n, q[0], q[1]))
    cols = ["form", "param_a", "param_b", "max_rel_dev", "force_max_pN", "lifetime_max_s", "ratio"]
    pd.DataFrame(fitted, columns=cols).to_csv(out_dir / "fitted_forms.csv", index=False)
    cols = ["form", "n_grid", "frac_catch", "force_max_q05_pN", "force_max_q95_pN"]
    pd.DataFrame(fractions, columns=cols).to_csv(out_dir / "catch_fractions.csv", index=False)
    pd.DataFrame(curves, columns=["curve", "force_pN", "lifetime_s"]).to_csv(
        out_dir / "tau_curves.csv", index=False
    )
    (out_dir / "lambda_forms.txt").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
