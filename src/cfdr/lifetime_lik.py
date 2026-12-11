"""Lifetimes-only likelihood of the CFDR chain under a force protocol F(t).

The observable is the absorption time T of each trajectory, or the censoring time when it
did not rupture. Density f(T) = d_1(F(T)) p_1(T), survival sum_{n>=1} p_n(T), where p(t)
solves dp/dt = M(F(t)) p from n0. N is marginalised over n0..10 with the Poisson(5) prior.

Propagation: exact matrix exponential on a grid of G steps per condition with F at the step
midpoint (second order in the step), plus one exact partial step to each T.
Limitation: the grid size G = 100 is fixed; tests/test_lifetime_lik.py checks it against a
4000-step reference. Increase G if F changes by more than ~1 pN per step.
Units: pN, nm, s; KBT in pN nm.
"""

import numpy as np
from scipy import stats
from scipy.linalg import expm
from scipy.special import logsumexp

from cfdr import protocols as P

KBT = P.KBT
N0 = P.N0
NS = np.arange(N0, 11)
LPN = P.LOGPN[NS - 1]
G = 100


def gen(F, N, p):
    """Batched generator: F array (...,) -> (..., N+1, N+1), M[to, from].

    Same convention as cfdr.ramp.gen_matrix.
    """
    F = np.asarray(F, float)
    M = np.zeros(F.shape + (N + 1, N + 1))
    lam = np.maximum((p["lambda0"] + p["lambda1"] * F) * np.exp(-p["lambda2"] * F), 0)
    for n in range(1, N + 1):
        d = n * p["koff0"] * np.exp(np.minimum(F * p["dx_off"] / (n * KBT), 500))
        b = ((N - n) * p["kon0"] * np.exp(-F * p["dx_on"] / KBT) + lam) if n < N else 0 * F
        M[..., n - 1, n] += d
        M[..., n, n] -= d + b
        if n < N:
            M[..., n + 1, n] += b
    return M


def prepare(proto, cond, T, cens):
    """Precompute the per-dataset time grid.

    T: lifetime or censoring time per trajectory; cond: condition index; cens: bool.
    Under constant force no grid is needed (h = 0): the partial step does all the work.
    The saturating protocol is flat after 18 s (6 TAU_F), so its grid stops there.
    """
    C = P.CONDS[proto]
    Ff = [P.Ffun(proto, c) for c in C]
    tend = np.zeros(len(C))
    if proto != "const":
        for k in range(len(C)):
            tend[k] = min(
                T[cond == k].max() if (cond == k).any() else 1.0, 18.0 if proto == "sat" else 1e9
            )
    h = tend / G
    tn = np.arange(G)[None, :] * h[:, None] + h[:, None] / 2  # (C, G) step midpoints
    Fmid = np.array([Ff[k](tn[k]) for k in range(len(C))])
    g = np.minimum(np.floor(T / np.where(h[cond] > 0, h[cond], np.inf)).astype(int), G)
    tg = g * h[cond]
    ln = T - tg
    Fp = np.array([Ff[cond[i]](tg[i] + ln[i] / 2) for i in range(len(T))])
    FT = np.array([Ff[cond[i]](T[i]) for i in range(len(T))])
    return dict(C=len(C), cond=cond, h=h, Fmid=Fmid, g=g, ln=ln, Fp=Fp, FT=FT, cens=cens)


def loglik(p, S):
    """Per-N log-likelihood plus log prior of N, for N in NS (array of len(NS))."""
    out = np.full(len(NS), -np.inf)
    for j, N in enumerate(NS):
        N = int(N)
        step = (
            expm(gen(S["Fmid"], N, p) * S["h"][:, None, None, None]) if S["h"].max() > 0 else None
        )  # (C, G, N+1, N+1)
        P_ = np.zeros((S["C"], G + 1, N + 1))
        P_[:, 0, N0] = 1
        if step is not None:
            for s in range(G):
                P_[:, s + 1] = np.einsum("cij,cj->ci", step[:, s], P_[:, s])
        else:
            P_[:] = P_[:, :1]
        ps = P_[S["cond"], S["g"]]
        Mp = expm(gen(S["Fp"], N, p) * S["ln"][:, None, None])
        pT = np.einsum("tij,tj->ti", Mp, ps)
        d1 = p["koff0"] * np.exp(np.minimum(S["FT"] * p["dx_off"] / KBT, 500))
        dens = d1 * pT[:, 1]
        surv = pT[:, 1:].sum(1)
        v = np.where(S["cens"], surv, dens)
        out[j] = np.sum(np.log(np.maximum(v, 1e-300))) + LPN[j] if np.all(v > 0) else -np.inf
    return out


def make_log_post(S):
    """Log posterior log_post(u, D=None) for the prepared dataset S (same priors as protocols)."""

    def log_post(u, D=None):
        if not (
            0.01 <= u[1] <= 2
            and 0.01 <= u[3] <= 2
            and u[4] >= 0
            and u[5] >= 0
            and 0.001 <= u[6] <= 1
        ):
            return -np.inf
        lp = (
            stats.norm.logpdf(u[0], -2.3, 1.0)
            + stats.norm.logpdf(u[2], -4.0, 1.5)
            + stats.halfnorm.logpdf(u[4], scale=0.5)
            + stats.halfnorm.logpdf(u[5], scale=0.5)
        )
        theta = dict(
            koff0=np.exp(u[0]),
            dx_off=u[1],
            kon0=np.exp(u[2]),
            dx_on=u[3],
            lambda0=u[4],
            lambda1=u[5],
            lambda2=u[6],
        )
        ll = logsumexp(loglik(theta, S))
        return lp + ll if np.isfinite(ll) else -np.inf

    return log_post
