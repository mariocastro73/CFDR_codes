"""Lifetimes-only likelihoods (cfdr.lifetime_lik, lifetime_tstp, lifetime_sr, sr_nt) against
independent fine-step matrix-exponential propagation."""

import numpy as np
from scipy.linalg import expm

from cfdr import lifetime_lik as L
from cfdr import protocols as P
from cfdr.ramp import gen_matrix

TH = dict(P.TRUE)


def indep(proto, c, T, cens, N=5):
    """Reference: fine-step midpoint propagation with cfdr.ramp.gen_matrix (4000 steps)."""
    Ff = P.Ffun(proto, c)
    v = np.zeros(N + 1)
    v[P.N0] = 1
    dt = T / 4000
    for s in range(4000):
        v = expm(gen_matrix(float(Ff((s + 0.5) * dt)), N, TH, P.KBT) * dt) @ v
    return (
        np.log(v[1:].sum())
        if cens
        else np.log(P.TRUE["koff0"] * np.exp(float(Ff(T)) * TH["dx_off"] / P.KBT) * v[1])
    )


def test_vs_independent():
    for proto, k, Ts, cens in (
        ("const", 2, [3.0, 12.0], False),
        ("ramp", 4, [3.0, 20.0], False),
        ("sat", 4, [2.0, 30.0], False),
        ("ramp", 1, [40.0], True),
    ):
        cond = np.full(len(Ts), k)
        S = L.prepare(proto, cond, np.array(Ts), np.full(len(Ts), cens))
        # only N=5 term: loglik returns per-N totals incl. prior; subtract prior
        got = L.loglik(TH, S)[0] - L.LPN[0]
        ref = sum(indep(proto, P.CONDS[proto][k], T, cens) for T in Ts)
        assert abs(got - ref) < 2e-3 * max(1, abs(ref)), (proto, got, ref)


def test_tstp_reduces_to_exponential():
    """k12=k21~0, w=1: single Bell pathway -> density k10(F) exp(-int k10) ; const F check."""
    from cfdr import lifetime_tstp as TS

    th = np.array([np.log(0.2), 0.3, -11.9, 0, -11.9, 0, -11.9, 0, 1.0])
    F = P.CONDS["const"][3]
    T = np.array([2.0, 5.0])
    S = L.prepare("const", np.full(2, 3), T, np.zeros(2, bool))
    k = 0.2 * np.exp(0.3 * F / P.KBT)
    assert abs(TS.loglik(th, S) - np.sum(np.log(k) - k * T)) < 1e-3


def test_sr_vs_independent():
    from cfdr import lifetime_sr as SR

    th = np.array([np.log(0.5), np.log(0.05), 0.4, np.log(0.3), 20.0])
    proto, k, T = "ramp", 4, 8.0
    c = P.CONDS[proto][k]
    Ff = P.Ffun(proto, c)
    S = L.prepare(proto, np.array([k]), np.array([T]), np.array([False]))
    v = np.array([1.0, 0, 0, 0])
    dt = T / 4000
    for s in range(4000):
        v = expm(SR.gen(float(Ff((s + 0.5) * dt)), th) * dt) @ v
    _, _, k1, _, pn = SR._r(float(Ff(T)), th)
    ref = np.log(2 * (1 - pn) * k1 * v[1] + k1 * v[2])
    assert abs(SR.loglik(th, S) - ref) < 2e-3 * max(1, abs(ref))


def test_sr_nt_vs_fullchain():
    """Path n=2 (t1) -> n=1 (t2) -> death at constant F, vs full 4-state expm; and n=1 -> birth."""
    from cfdr import lifetime_sr as SR
    from cfdr import sr_nt as NT

    th = np.array([np.log(0.5), np.log(0.05), 0.4, np.log(0.3), 20.0])
    F = 10.0
    t1, t2 = 1.7, 2.3
    D = dict(
        traj=np.zeros(2),
        n=np.array([2, 1]),
        ts=np.array([0, t1]),
        te=np.array([t1, t1 + t2]),
        Fs=np.full(2, F),
        Fe=np.full(2, F),
        evt=np.array([0, 0]),
        dur=np.array([t1, t2]),
    )
    M = SR.gen(F, th)
    k11, k12, k1, k2, pn = SR._r(F, th)
    A = (
        M[1:3, 1:3] + np.diag([2 * k11, k12]) * 0
    )  # sub-block p10,p01 (leaks to p11 included on diagonal)
    A = np.array([[-2 * (k11 + k1), 0], [2 * pn * k1, -(k12 + k1)]])
    v = expm(A * t2) @ np.array([1.0, 0])
    ref = -k2 * t1 + np.log(k2) + np.log(v @ np.array([2 * (1 - pn) * k1, k1]))
    assert abs(NT.loglik(th, D, np.array([3]), "const") - ref) < 1e-4
    D2 = dict(D)
    D2["evt"] = np.array([0, 1])
    ref2 = -k2 * t1 + np.log(k2) + np.log(v @ np.array([2 * k11, k12]))
    got = NT.loglik(
        th, D2, np.array([P.CONDS["const"].index(10)]) if False else np.array([3]), "const"
    )
    assert abs(got - ref2) < 1e-4, (got, ref2)
