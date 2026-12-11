"""Steered-MD contact counts n(t) and estimated force F(t) for the CFDR frame likelihood.

Data: TCR-pMHC steered MD (Garcia lab, 2018), catch and slip complexes; one trajectory each.
Units: pN, ns, nm (positions in the CSV are in Angstrom). Protocol (STAR Methods): spring
ks = 1 kcal/mol/A^2 on the TCR centre of mass, pulled at v = 20 A/ns for 2 ns.
Assumptions not stated in the data: the 600 frames span the 2 ns uniformly (dt = 3.33 ps) and the
pulled point starts at x0 = x_A(0).
The raw spring force is the difference of two ~40 A numbers and therefore noisy, so only smooth
parametric fits of it are used, never F_raw itself.
The CSV directory defaults to data/md and can be overridden with the MD_CSV_DIR variable.
"""

import os

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from cfdr.paths import DATA

KS = 69.479  # pN/A  (1 kcal/mol/A^2)
V = 20.0  # A/ns
DT = 2.0 / 600  # ns per frame
CSV_DIR = os.environ.get("MD_CSV_DIR", str(DATA / "md"))


def load(case, stride=1):
    """Load trajectory ``case`` ('catch' or 'slip').

    Returns dict with t [ns], x [A] and integer n (cleaned, truncated after the first n=0), the
    untruncated tfull and xfull, dt [ns per kept step], case and absorbed (whether n reaches 0).
    """
    d = pd.read_csv(os.path.join(CSV_DIR, f"hbonds_summary_{case}_v2_clean.csv"))
    n = d.n_clean.values.astype(int)
    x = d.x_A.values.astype(float)
    t = np.arange(len(n)) * DT
    end = int(np.argmax(n == 0)) + 1 if (n == 0).any() else len(n)
    sl = slice(0, end, stride)
    assert np.abs(np.diff(n[sl])).max() <= 1, (
        "n_clean must satisfy |dn|<=1 (use stride=1)" if stride == 1 else ""
    )
    return dict(
        t=t[sl],
        x=x[sl],
        tfull=t,
        xfull=x,
        n=n[sl],
        dt=DT * stride,
        case=case,
        absorbed=bool((n == 0).any()),
    )


def f_raw(t, x):
    """Spring force [pN] from the pulled-point position minus the TCR position."""
    return KS * (x[0] + V * t - x)


def _sat(t, A, B):
    return A * (1 - np.exp(-B * t))


def force_model(D, kind):
    """Return (F(t) callable, params dict) for a parametric fit of the spring force.

    kind: 'ramp' (least-squares line F0 + k t), 'const' (plateau F of the saturating fit) or
    'sat' (Finf (1 - exp(-B t))). The fit uses the whole pull, not only the part before absorption.
    """
    t, F = D["tfull"], f_raw(D["tfull"], D["xfull"])
    if kind == "ramp":
        b, a = np.polyfit(t, F, 1)
        return (lambda s: a + b * np.asarray(s)), dict(kind=kind, F0=a, k=b)
    (A, B), _ = curve_fit(_sat, t, F, p0=[100, 2], maxfev=20000)
    if kind == "const":
        return (lambda s: A + 0 * np.asarray(s)), dict(kind=kind, F=A)
    if kind == "sat":
        return (lambda s: _sat(np.asarray(s), A, B)), dict(kind=kind, Finf=A, B=B)
    raise ValueError(kind)


def step_forces(D, Ffun):
    """Mean force over each frame step by the midpoint rule (F is smooth on the step scale)."""
    t = D["t"]
    return Ffun(0.5 * (t[1:] + t[:-1]))
