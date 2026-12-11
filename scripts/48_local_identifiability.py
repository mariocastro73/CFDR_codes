"""Local (Fisher) identifiability of the mean lifetime tau(F) alone, per model.

Paper result: reply point on identifiability (how many parameter directions a force-lifetime
curve constrains for TP, TSTP, SR and CFDR), over random parameter sets with a catch-slip shape.
Fisher matrix = J^T J / sigma^2 with J = d ln tau(F_i) / d theta (forward differences; theta on
log scale for rates, natural for distances in nm), sigma = 0.1 (10 % error on ln tau),
30 forces 0.5..40 pN. A direction counts as identified if its Fisher eigenvalue > 4 (sd < 0.5
in theta units along it). CFDR: exact mean lifetime (cfdr.mfpt), N = 5, n0 = 5, lambda0 = 0
fixed (6 free parameters). Up to 150 accepted sets per model (seeded, rng seed 1).

Usage: uv run python scripts/48_local_identifiability.py      (deterministic, ~1 min)
Outputs (results/48_local_identifiability/):
  identified_counts.csv  model, set_index, n_params, n_identified (one row per accepted set)
  summary.csv            model, n_params, n_sets, median_identified, min_identified,
                         max_identified, frac_full_rank, n_tries
  local_identifiability.txt  text version of summary.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr.mfpt import mean_lifetime
from cfdr.paths import results_dir

KBT = 4.114
FS = np.linspace(0.5, 40, 30)
SIG = 0.1
N = 5


def tp(F, th):
    """Two pathways: tau = 1 / (k1 + k2); th = [ln k10, x1, ln k20, x2]."""
    return 1 / (np.exp(th[0] + th[1] * F / KBT) + np.exp(th[2] + th[3] * F / KBT))


def tstp(F, th):
    """Two states, two pathways; th = [ln k10, x10, ln k20, x20, ln k12, x12, ln k21, x21, w]."""
    out = []
    for f in F:

        def e(a, b, f=f):
            return np.exp(th[a] + th[b] * f / KBT)

        k10, k20, k12, k21 = e(0, 1), e(2, 3), e(4, 5), e(6, 7)
        A = np.array([[-(k12 + k10), k21], [k12, -(k21 + k20)]])
        out.append(np.ones(2) @ np.linalg.solve(-A, np.array([th[8], 1 - th[8]])))
    return np.array(out)


def sr(F, th):
    """Sliding-rebinding (Lou-Zhu), N = 2 with p_n = sin(pi F / (2 f0)).

    th = [ln k11, ln k1_0, a, ln k12, f0].
    """
    out = []
    for f in F:
        k11, k12, k1 = np.exp(th[0]), np.exp(th[3]), np.exp(th[1] + th[2] * f / KBT)
        k2 = 2 * np.exp(th[1] + th[2] * f / (2 * KBT))
        pn = 1.0 if f >= th[4] else np.sin(np.pi * f / (2 * th[4]))
        A = np.array([[-k2, 2 * k11, k12], [k2, -2 * (k11 + k1), 0], [0, 2 * pn * k1, -(k12 + k1)]])
        out.append(np.ones(3) @ np.linalg.solve(-A, np.array([1.0, 0, 0])))
    return np.array(out)


def cfdr(F, th):
    """CFDR mean lifetime from n0 = N; th = [ln koff0, dx_off, ln kon0, dx_on, l0, l1, l2]."""
    return np.array(
        [
            mean_lifetime(f, N, np.exp(th[0]), th[1], np.exp(th[2]), *th[3:7], kBT=KBT)[N - 1]
            for f in F
        ]
    )


def draw(name, rng):
    def U(a, b):
        return rng.uniform(a, b)

    def X():
        return rng.uniform(-1, 1)

    if name == "TP":
        return np.array([U(-6, 0), X(), U(-6, 0), X()])
    if name == "TSTP":
        return np.array([U(-6, 0), X(), U(-6, 0), X(), U(-6, 0), X(), U(-6, 0), X(), U(0.05, 0.95)])
    if name == "SR":
        return np.array([U(-6, 0), U(-6, 0), U(0.2, 1.5) * 1, U(-6, 0), U(5, 60)])
    if name == "CFDR":
        return np.array(
            [U(-4, -1), U(0.1, 1), U(-6, -1), U(0.05, 1), 0.0, U(0.01, 0.2), U(0.01, 0.2)]
        )


MODELS = dict(TP=(tp, 4), TSTP=(tstp, 9), SR=(sr, 5), CFDR=(cfdr, 7))


def jac(f, th):
    J = []
    base = np.log(f(FS, th))
    for j in range(len(th)):
        h = 1e-4 * max(1, abs(th[j]))
        t2 = th.copy()
        t2[j] += h
        J.append((np.log(f(FS, t2)) - base) / h)
    return np.array(J).T


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    out_dir = results_dir(Path(__file__).stem)
    rng = np.random.default_rng(1)
    out = [
        "model  n_params  n_sets(catch-slip)  median #identified directions (eig>4)  min..max  "
        "frac. sets with full rank"
    ]
    rows, summary = [], []
    for name, (f, p) in MODELS.items():
        cnt = []
        tries = 0
        while len(cnt) < 150 and tries < 20000:
            tries += 1
            th = draw(name, rng)
            try:
                T = f(FS, th)
                if not np.all(np.isfinite(T)) or np.any(T <= 0):
                    continue
                i = T.argmax()
                # catch-slip shape only: interior maximum at least 10 % above both ends
                if i < 1 or i > len(FS) - 2 or T[i] < 1.1 * T[0] or T[i] < 1.1 * T[-1]:
                    continue
                ev = np.linalg.eigvalsh(jac(f, th).T @ jac(f, th) / SIG**2)
                k = int((ev > 4).sum())
                if name == "CFDR":  # lambda0 fixed at 0: drop its column (6 free parameters)
                    Jc = jac(f, th)[:, [0, 1, 2, 3, 5, 6]]
                    k = int((np.linalg.eigvalsh(Jc.T @ Jc / SIG**2) > 4).sum())
                cnt.append(k)
            except Exception:  # singular solves / overflow for extreme draws: skip the set
                continue
        pp = 6 if name == "CFDR" else p
        cnt = np.array(cnt)
        out.append(
            f"{name:5s} {pp:2d}  {len(cnt):4d}  median {np.median(cnt):.0f}  "
            f"{cnt.min()}..{cnt.max()}  {np.mean(cnt == pp):.2f}   (tries {tries})"
        )
        rows += [(name, j, pp, int(k)) for j, k in enumerate(cnt)]
        summary.append(
            (name, pp, len(cnt), np.median(cnt), cnt.min(), cnt.max(), np.mean(cnt == pp), tries)
        )
    cols = ["model", "set_index", "n_params", "n_identified"]
    pd.DataFrame(rows, columns=cols).to_csv(out_dir / "identified_counts.csv", index=False)
    cols = [
        "model", "n_params", "n_sets", "median_identified", "min_identified", "max_identified",
        "frac_full_rank", "n_tries",
    ]  # fmt: skip
    pd.DataFrame(summary, columns=cols).to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "local_identifiability.txt").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
