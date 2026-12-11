"""Sliding-rebinding (SR) model, lifetimes-only likelihood under F(t) and lifetime sampler.

Model of Lou & Zhu (2007, Biophys J 92:1471, Eq. 6) with N = 2 bonds. States, in this order:
p11 (both bound), p10 (one bound, rebinding possible), p01 (slid state), p00 (absorbing).

    dp11/dt = 2 k11 p10 + k12 p01 - k2 p11
    dp10/dt = k2 p11 - 2 (k11 + k1) p10
    dp01/dt = 2 pn k1 p10 - (k12 + k1) p01
    dp00/dt = 2 (1 - pn) k1 p10 + k1 p01

k1(F) = k10 exp(a F / kBT) (one bond bears the whole force), k2(F) = 2 k1(F/2); k11 and k12 are
force independent. pn(F) = sin(pi F / (2 f0)) for F < f0 and 1 above (Zhu Eq. 4, rising
monotonically from 0 to 1). Limitation: this form of pn follows our reading of Zhu Eq. 4.

Parameter vector th = [log k11, log k10, a (nm), log k12, f0 (pN)]; rates in 1/s.
Every trajectory starts in p11. The likelihood uses the same grid machinery as cfdr.lifetime_lik.
"""

import numpy as np
from scipy.linalg import expm

from cfdr.lifetime_lik import KBT, G

LO = np.array([-12, -12, 0.001, -12, 1.0])
HI = np.array([6, 6, 5.0, 6, 300.0])


def _r(F, th):
    """Rates (k11, k12, k1(F), k2(F), pn(F)); exponents are clipped to avoid overflow."""
    F = np.asarray(F, float)
    k1 = np.exp(np.clip(th[1] + th[2] * F / KBT, -50, 50))
    k2 = 2 * np.exp(np.clip(th[1] + th[2] * F / (2 * KBT), -50, 50))
    pn = np.where(F >= th[4], 1.0, np.sin(np.pi * np.clip(F, 0, th[4]) / (2 * th[4])))
    return np.exp(th[0]), np.exp(th[3]), k1, k2, pn


def gen(F, th):
    """Generator M[..., to, from] over (p11, p10, p01, p00) for an array of forces F."""
    k11, k12, k1, k2, pn = _r(F, th)
    M = np.zeros(np.shape(F) + (4, 4))
    M[..., 0, 0] = -k2
    M[..., 0, 1] = 2 * k11
    M[..., 0, 2] = k12
    M[..., 1, 0] = k2
    M[..., 1, 1] = -2 * (k11 + k1)
    M[..., 2, 1] = 2 * pn * k1
    M[..., 2, 2] = -(k12 + k1)
    M[..., 3, 1] = 2 * (1 - pn) * k1
    M[..., 3, 2] = k1
    return M


def loglik(th, S):
    """Log-likelihood of the lifetimes in S (from lifetime_lik.prepare); -inf outside [LO, HI]."""
    if np.any(th < LO) or np.any(th > HI):
        return -np.inf
    P_ = np.zeros((S["C"], G + 1, 4))
    P_[:, 0, 0] = 1
    if S["h"].max() > 0:
        step = expm(gen(S["Fmid"], th) * S["h"][:, None, None, None])
        for s in range(G):
            P_[:, s + 1] = np.einsum("cij,cj->ci", step[:, s], P_[:, s])
    else:
        P_[:] = P_[:, :1]
    ps = P_[S["cond"], S["g"]]
    pT = np.einsum("tij,tj->ti", expm(gen(S["Fp"], th) * S["ln"][:, None, None]), ps)
    _, _, k1, _, pn = _r(S["FT"], th)
    flux = 2 * (1 - pn) * k1 * pT[:, 1] + k1 * pT[:, 2]  # probability flux into p00 at T
    v = np.where(S["cens"], pT[:, :3].sum(1), flux)
    return float(np.sum(np.log(np.maximum(v, 1e-300)))) if np.all(v > 0) else -np.inf


def sample_lifetimes(th, Ff, tmax, n, rng, ns=6000):
    """Draw n lifetimes by inverse-CDF sampling of the survival S(t), propagated on a fine grid
    of ns steps with F(t) = Ff(t) at step midpoints. Returns (T, censored); censored T = tmax."""
    h = tmax / ns
    t = (np.arange(ns) + 0.5) * h
    M = gen(Ff(t), th)
    p = np.array([1.0, 0, 0, 0])
    S = [1.0]
    for s in range(ns):
        p = expm(M[s] * h) @ p
        S.append(p[:3].sum())
    S = np.array(S)
    grid = np.arange(ns + 1) * h
    u = rng.random(n)
    T = np.full(n, np.inf)
    ok = u > S[-1]
    T[ok] = np.interp(-u[ok], -S, grid)  # S is decreasing, np.interp needs increasing abscissae
    return np.where(ok, T, tmax), ~ok
