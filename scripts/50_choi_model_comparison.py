"""CFDR versus two-pathway (TP) and two-state two-pathway (TSTP) models on the Choi et al. data.

Paper result: reply point R3.4 (model comparison by chi2/AIC on the TCR-pMHC mean lifetimes,
and the lifetime coefficient of variation each fit predicts).
Same Gaussian likelihood as 40_choi_bayesian_fit.py (sd = max(SEM, 5 %)), so
-2 log L = chi2 + const and AIC = chi2 + 2k (constant dropped).
All models by maximum likelihood (two chained Nelder-Mead runs per start):
  CFDR (7 par, N = 5, n0 = N): starts = the 3 best of every 200th posterior sample of
       results/40_choi_bayesian_fit/<pair>_N5_full.npz;
  TP   (4 par): k(F) = kc exp(-xc F/kBT) + ks exp(xs F/kBT), tau = 1/k, xc, xs in [0, 2] nm;
       40 random starts + 1 fixed;
  TSTP (9 par): cfdr.lifetime_tstp rates, tau = 1^T (-M)^{-1} p0, p0 = (w, 1 - w); 40 random starts.
CV at fixed forces for each ML fit (phase-type moments, E[T^2] = 2 1^T A^-2 p0); TP is a single
exponential, CV = 1. Random starts use one generator (seed 3) shared across the pairs in order.

Usage: OMP_NUM_THREADS=1 uv run python scripts/50_choi_model_comparison.py
(needs the script-40 chains listed above)
Outputs (results/50_choi_model_comparison/):
  model_comparison.csv  pair, model, n_points, k, chi2, AIC, best_AIC (bool), params (best-fit
                        vector, sampled coordinates), cv_F0, cv_F5, cv_F10, cv_F20, cv_F30
  model_comparison.txt  text version
Functions tau_cfdr, chi2 and fit are reused by 51_choi_nested_ml.py.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from cfdr import lifetime_tstp as T
from cfdr.mfpt import cfdr_generator, mean_first_passage
from cfdr.paths import DATA, RESULTS, results_dir

KBT = 4.114
PAIRS = ("OVA", "A2", "G4", "E1")
CV_FORCES = [0.0, 5.0, 10.0, 20.0, 30.0]


def load_pair(name):
    d = np.loadtxt(DATA / "choi2023" / f"Naive_OT1_and_{name}.txt")
    return d[:, 0], d[:, 1], np.maximum(d[:, 2], 0.05 * d[:, 1])


def gen_cfdr(F, u, N=5):
    """CFDR sub-generator; u = [log koff0, dx_off, log kon0, dx_on, lambda0, lambda1, lambda2]."""
    return cfdr_generator(F, N, np.exp(u[0]), u[1], np.exp(u[2]), *u[3:7], kBT=KBT)


def tau_cfdr(F, u, N=5):
    """Mean lifetime from n0 = N; nan outside the prior bounds of script 40."""
    if not (
        0.01 <= u[1] <= 2 and 0.01 <= u[3] <= 2 and u[4] >= 0 and u[5] >= 0 and 0.001 <= u[6] <= 1
    ):
        return np.nan
    return mean_first_passage(gen_cfdr(F, u, N))[N - 1]


def cv(A, p0):
    """Lifetime CV from initial distribution p0; A acts on column vectors (dP/dt = A P)."""
    m1 = np.linalg.solve(-A.T, np.ones(len(p0)))
    m2 = 2 * np.linalg.solve(-A.T, m1)
    return float(np.sqrt(p0 @ m2 - (p0 @ m1) ** 2) / (p0 @ m1))


def tau_tp(F, u):
    """u = [log kc, xc, log ks, xs]."""
    if not (0 <= u[1] <= 2 and 0 <= u[3] <= 2):
        return np.nan
    return 1 / (np.exp(u[0] - u[1] * F / KBT) + np.exp(u[2] + u[3] * F / KBT))


def tau_tstp(F, u):
    if np.any(u < T.LO) or np.any(u > T.HI):
        return np.nan
    M = T.gen(np.float64(F), u)
    return float(np.ones(2) @ np.linalg.solve(-M, np.array([u[8], 1 - u[8]])))


def chi2(f, u, Fd, Td, Sd):
    """Chi-square of the model f(F, u); 1e12 outside bounds or for invalid lifetimes."""
    with np.errstate(all="ignore"):
        try:
            mu = np.array([f(F, u) for F in Fd])
        except np.linalg.LinAlgError:
            return 1e12
    if np.all(np.isfinite(mu)) and np.all(mu > 0):
        return float(((Td - mu) / Sd) @ ((Td - mu) / Sd))
    return 1e12


def fit(f, starts, Fd, Td, Sd):
    """Best (chi2, u) over starts; each start runs Nelder-Mead twice (restart from its end)."""
    best = (np.inf, None)
    opts = dict(maxiter=20000, maxfev=20000, xatol=1e-6, fatol=1e-8)
    for x0 in starts:
        r = minimize(lambda u: chi2(f, u, Fd, Td, Sd), x0, method="Nelder-Mead", options=opts)
        r = minimize(lambda u: chi2(f, u, Fd, Td, Sd), r.x, method="Nelder-Mead", options=opts)
        if r.fun < best[0]:
            best = (r.fun, r.x)
    return best


def best_samples(path, Fd, Td, Sd, f=tau_cfdr, k=3, l1zero=False):
    """The k lowest-chi2 points among every 200th posterior sample of a script-40 chain file."""
    ch = np.load(path)["chains"].reshape(-1, 7)[::200].copy()
    if l1zero:
        ch[:, 5] = 0
    c2 = np.array([chi2(f, x, Fd, Td, Sd) for x in ch])
    return [ch[i] for i in np.argsort(c2)[:k]]


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    out_dir = results_dir(Path(__file__).stem)
    chains_dir = RESULTS / "40_choi_bayesian_fit"
    rng = np.random.default_rng(3)
    out = ["pair n | chi2 / AIC (k): CFDR (7) | TP (4) | TSTP (9) | best AIC"]
    # Self-checks: single-state CV = 1; TSTP without interconversion and w = 1 gives 1/k10.
    u = np.array([np.log(2.0), 0.1, 0, 0, -12, 0, -12, 0, 1.0])
    assert abs(cv(np.array([[-2.0]]), np.array([1.0])) - 1) < 1e-12
    assert abs(tau_tstp(3.0, u) - 1 / (2 * np.exp(0.1 * 3 / KBT))) < 1e-3
    rows = []
    for name in PAIRS:
        Fd, Td, Sd = load_pair(name)
        st = best_samples(chains_dir / f"Naive_OT1_and_{name}_N5_full.npz", Fd, Td, Sd)
        rc = fit(tau_cfdr, st, Fd, Td, Sd)
        tp_starts = [
            np.array([rng.normal(0, 2), rng.uniform(0, 2), rng.normal(-2, 2), rng.uniform(0, 1)])
            for _ in range(40)
        ]
        rt = fit(tau_tp, tp_starts + [np.array([-1.0, 0.0, 1.0, 0.3])], Fd, Td, Sd)
        tstp_starts = [
            np.concatenate([rng.uniform(lo, hi, 1) for lo, hi in [(-6, 2), (-1, 1)] * 4 + [(0, 1)]])
            for _ in range(40)
        ]
        rs = fit(tau_tstp, tstp_starts, Fd, Td, Sd)
        a = {"CFDR": rc[0] + 14, "TP": rt[0] + 8, "TSTP": rs[0] + 18}
        best = min(a, key=a.get)
        out.append(
            f"{name} {len(Fd)} | {rc[0]:.1f} / {a['CFDR']:.1f} | {rt[0]:.1f} / {a['TP']:.1f} | "
            f"{rs[0]:.1f} / {a['TSTP']:.1f} | {best}"
        )
        out.append(f"   TP params [log kc, xc, log ks, xs] = {np.round(rt[1], 3).tolist()}")
        e = np.zeros(5)
        e[-1] = 1
        cv_c = [cv(gen_cfdr(F, rc[1]).T, e) for F in CV_FORCES]
        p0s = np.array([rs[1][8], 1 - rs[1][8]])
        cv_s = [cv(T.gen(np.float64(F), rs[1]), p0s) for F in CV_FORCES]
        out.append(
            f"   CV at F={CV_FORCES}: CFDR {[round(c, 2) for c in cv_c]} "
            f"TSTP {[round(c, 2) for c in cv_s]} TP 1"
        )
        print(out[-2], flush=True)
        for model, k, r, cvs in (
            ("CFDR", 7, rc, cv_c),
            ("TP", 4, rt, [1.0] * len(CV_FORCES)),
            ("TSTP", 9, rs, cv_s),
        ):
            row = dict(
                pair=name, model=model, n_points=len(Fd), k=k, chi2=r[0], AIC=a[model],
                best_AIC=model == best, params=" ".join(f"{x:.6g}" for x in r[1]),
            )  # fmt: skip
            row.update({f"cv_F{F:g}": c for F, c in zip(CV_FORCES, cvs, strict=True)})
            rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "model_comparison.csv", index=False)
    (out_dir / "model_comparison.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
