"""Catch/slip classification of CFDR parameters under a force protocol.

Same reference as the constant-force criterion (scripts/07_phase_diagrams.py): a set is catch
iff the protocol observable exceeds (1 + tol) x tau_m(0) somewhere on the design grid, with
start state m = min(5, N).
  const: tau_m(F), exact MFPT of the absorbing chain, 0 < F <= 60 pN.
  sat:   T(F_inf), exact mean absorption time under F(t) = F_inf (1 - exp(-t / tau_F)), tau_F = 3 s.
  ramp:  T(k) = E[F*](k) / k with E[F*] = int_0^60 (1 - p0(F)) dF and dp/dF = M(F) p / k (exact,
         forward in F): the mean absorption time under F(t) = k t.
"""

import numpy as np
from scipy.integrate import solve_ivp

from cfdr.ramp import gen_matrix

KBT, TAU_F, FMAX = 4.114, 3.0, 60.0


def tau_const(F, p, N, m):
    M = gen_matrix(F, N, p, KBT)
    A = M[1:, 1:]
    e = np.zeros(N)
    e[m - 1] = 1.0
    return float(np.sum(np.linalg.solve(-A, e)))


def sat_T(Finf, p, N, m):
    def rhs(t, y):
        dy = gen_matrix(Finf * (1.0 - np.exp(-t / TAU_F)), N, p, KBT) @ y[:-1]
        return np.r_[dy, y[:-1][1:].sum()]  # last entry integrates survival = mean absorption time

    def ev(t, y):
        return y[:-1][1:].sum() - 1e-6

    ev.terminal = True
    s = solve_ivp(
        rhs,
        [0, 5000.0],
        np.r_[np.eye(N + 1)[m], 0.0],
        method="LSODA",
        rtol=1e-8,
        atol=1e-12,
        events=ev,
    )
    return float(s.y[-1, -1])


def ramp_T(k, p, N, m, Fmax=FMAX):
    def rhs(F, y):
        return gen_matrix(F, N, p, KBT) @ y / k

    s = solve_ivp(
        rhs, [0, Fmax], np.eye(N + 1)[m], method="LSODA", rtol=1e-8, atol=1e-11, dense_output=True
    )
    Fg = np.linspace(0, Fmax, 1201)
    return float(np.trapezoid(1.0 - s.sol(Fg)[0], Fg)) / k


def is_catch(proto, p, grid, tol=0.01):
    """grid: design values (F, F_inf or k). Returns (catch, observable at each grid value)."""
    N = int(p["N"])
    m = min(5, N)
    tau0 = tau_const(0.0, p, N, m)
    f = {
        "const": lambda g: tau_const(g, p, N, m),
        "sat": lambda g: sat_T(g, p, N, m),
        "ramp": lambda g: ramp_T(g, p, N, m),
    }[proto]
    T = np.array([f(g) for g in grid])
    return bool(np.nanmax(T) > (1 + tol) * tau0), T
