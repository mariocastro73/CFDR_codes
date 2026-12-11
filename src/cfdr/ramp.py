"""CFDR chain under a time-dependent force F(t).

Tools shared by the force-protocol studies:

- ``gen_matrix``: generator of the birth-death chain at a given force.
- ``ramp_survival`` / ``ramp_moments``: forward equation for a linear ramp F = F0 + k t,
  integrated in the force variable.
- ``simulate_ramp``: exact stochastic simulation by thinning, for any non-decreasing F(t).
- ``ramp_loglik``: exact path log-likelihood when F is linear in t within each interval
  (hazard integrals done analytically).

Units: pN, nm, s; kBT in pN nm.
"""

import math

import numpy as np
from scipy.integrate import solve_ivp

from cfdr import rates as R

PN = ["koff0", "dx_off", "kon0", "dx_on", "lambda0", "lambda1", "lambda2"]


def gen_matrix(F, N, p, kBT):
    """Generator M[to, from] on states 0..N, so that dp/dt = M p. State 0 is absorbing."""
    M = np.zeros((N + 1, N + 1))
    for n in range(1, N + 1):
        d = float(R.death_rate(n, F, N, p["koff0"], p["dx_off"], kBT))
        b = float(
            R.birth_rate(
                n, F, N, p["kon0"], p["dx_on"], kBT, p["lambda0"], p["lambda1"], p["lambda2"]
            )
        )
        M[n - 1, n] += d
        M[n, n] -= d + b
        if n < N:
            M[n + 1, n] += b
    return M


def ramp_survival(k, F0, Fmax, N, n0, p, kBT, nF=2001, rtol=1e-10, atol=1e-14):
    """Solve dp/dF = M(F) p / k for a linear ramp of loading rate k (pN/s).

    Returns the force grid (nF,) and the state probabilities p(F) with shape (N+1, nF).
    """
    y0 = np.zeros(N + 1)
    y0[n0] = 1.0
    Fg = np.linspace(F0, Fmax, nF)
    sol = solve_ivp(
        lambda F, y: gen_matrix(F, N, p, kBT) @ y / k,
        (F0, Fmax),
        y0,
        method="Radau",
        t_eval=Fg,
        rtol=rtol,
        atol=atol,
        jac=lambda F, y: gen_matrix(F, N, p, kBT) / k,
    )
    assert sol.success, sol.message
    return Fg, sol.y


def ramp_moments(Fg, P):
    """Survival S(F), mean rupture force over the absorbed mass, and absorbed fraction."""
    S = P[1:].sum(0)
    cdf = 1.0 - S
    f = np.gradient(cdf, Fg)
    absorbed = cdf[-1]
    meanF = np.trapezoid(Fg * f, Fg) / absorbed if absorbed > 0 else np.nan
    return S, meanF, absorbed


def _lam_bound(p, Fcap):
    """Upper bound of the immigration rate lambda(F) on [0, Fcap] (used by the thinning)."""
    Fg = np.linspace(0, Fcap, 4001)
    return float(np.max(R.lambda_immigration(Fg, p["lambda0"], p["lambda1"], p["lambda2"])))


def simulate_ramp(k, F0, n_traj, N, n0, p, kBT, t_max, rng, Ffun=None):
    """Simulate n_traj trajectories exactly by thinning, censored at t_max.

    Ffun(t) is optional and must be non-decreasing; the default is F0 + k t. The death rate
    increases with F, so it is bounded on a window [t, t_w] by its value at t_w; the window
    is chosen so that this bound is at most twice the current rate.

    Returns a dict of interval arrays (traj, n, ts, te, Fs, Fe, evt, dur; evt 0 death,
    1 birth, 2 censored), the per-trajectory rupture force Fstar (nan if censored) and the
    thinning acceptance rate.
    """
    Ff = Ffun if Ffun is not None else (lambda t: F0 + k * t)
    koff0, dx_off, kon0, dx_on = p["koff0"], p["dx_off"], p["kon0"], p["dx_on"]
    l0, l1, l2 = p["lambda0"], p["lambda1"], p["lambda2"]
    lam_max = _lam_bound(p, Ff(t_max) + 1.0)
    exp = math.exp
    out = {c: [] for c in ("traj", "n", "ts", "te", "Fs", "Fe", "evt")}
    Fstar = np.full(n_traj, np.nan)
    nprop = 0
    for i in range(n_traj):
        n, t_last, t = n0, 0.0, 0.0
        while True:
            if n == 0:
                Fstar[i] = Ff(t_last)
                break
            F_now = Ff(t)
            slope = max((Ff(t + 1e-3) - F_now) / 1e-3, 1e-9)
            w = n * kBT * math.log(2.0) / dx_off / slope
            t_w = min(t + w, t_max)
            dmax = n * koff0 * exp(min(Ff(t_w) * dx_off / (n * kBT), 500.0))
            bmax = (N - n) * kon0 * exp(-F_now * dx_on / kBT) + lam_max if n < N else 0.0
            tot = dmax + bmax
            dt = rng.exponential(1.0 / tot)
            nprop += 1
            if t + dt >= t_w:
                t = t_w
                if t >= t_max:
                    out["traj"].append(i)
                    out["n"].append(n)
                    out["ts"].append(t_last)
                    out["te"].append(t_max)
                    out["Fs"].append(Ff(t_last))
                    out["Fe"].append(Ff(t_max))
                    out["evt"].append(2)
                    break
                continue
            t += dt
            F = Ff(t)
            d = n * koff0 * exp(min(F * dx_off / (n * kBT), 500.0))
            b = (
                ((N - n) * kon0 * exp(-F * dx_on / kBT) + max((l0 + l1 * F) * exp(-l2 * F), 0.0))
                if n < N
                else 0.0
            )
            u = rng.random() * tot
            if u < d:
                ev, n_new = 0, n - 1
            elif u < d + b:
                ev, n_new = 1, n + 1
            else:
                continue  # rejected proposal
            out["traj"].append(i)
            out["n"].append(n)
            out["ts"].append(t_last)
            out["te"].append(t)
            out["Fs"].append(Ff(t_last))
            out["Fe"].append(F)
            out["evt"].append(ev)
            n, t_last = n_new, t
    res = {c: np.asarray(v) for c, v in out.items()}
    res["dur"] = res["te"] - res["ts"]
    res["Fstar"] = Fstar
    res["accept_rate"] = len(res["n"]) / max(nprop, 1)
    return res


def concat(ds):
    """Concatenate interval dicts, re-indexing trajectories so that ids stay unique."""
    out, off = {c: [] for c in ("traj", "n", "ts", "te", "Fs", "Fe", "evt", "dur")}, 0
    for d in ds:
        for c in out:
            out[c].append(d[c] + (off if c == "traj" else 0))
        off += int(d["traj"].max()) + 1
    return {c: np.concatenate(v) for c, v in out.items()}


def _phi(x):
    """(e^x - 1) / x, stable near x = 0."""
    x = np.asarray(x, float)
    out = np.ones_like(x)
    m = np.abs(x) > 1e-8
    out[m] = np.expm1(x[m]) / x[m]
    return out


def _lam_int(Fs, Fe, dur, l0, l1, l2):
    """Integral of lambda(F(t)) dt over an interval where F is linear in t.

    Uses dt = dur/dF dF and the antiderivative G of lambda(F); short force spans fall back
    to the trapezoid rule to avoid dividing by dF ~ 0.
    """

    def G(F):
        return -np.exp(-l2 * F) * ((l0 + l1 * F) / l2 + l1 / l2**2)

    def lam(F):
        return (l0 + l1 * F) * np.exp(-l2 * F)

    dF = Fe - Fs
    small = np.abs(dF) < 1e-4
    out = np.empty_like(Fs)
    out[small] = dur[small] * 0.5 * (lam(Fs[small]) + lam(Fe[small]))
    ns = ~small
    out[ns] = dur[ns] * (G(Fe[ns]) - G(Fs[ns])) / dF[ns]
    return out


def ramp_loglik(D, p, N, kBT):
    """Exact path log-likelihood with F linear in t within each interval.

    D: dict with n, Fs, Fe, dur, evt (0 death, 1 birth, 2 censored). The jump rate of the
    event closing an interval is evaluated at Fe.
    """
    n = D["n"].astype(float)
    Fs, Fe, dur, evt = D["Fs"], D["Fe"], D["dur"], D["evt"]
    a = p["dx_off"] / (n * kBT)
    b = -p["dx_on"] / kBT
    dF = Fe - Fs
    H_d = n * p["koff0"] * dur * np.exp(a * Fs) * _phi(a * dF)
    bm = (n < N) & (n > 0)
    H_b = np.where(bm, (N - n) * p["kon0"] * dur * np.exp(b * Fs) * _phi(b * dF), 0.0)
    H_l = np.where(bm, _lam_int(Fs, Fe, dur, p["lambda0"], p["lambda1"], p["lambda2"]), 0.0)
    ll = -np.sum(H_d + H_b + H_l)
    isd, isb = evt == 0, evt == 1
    d_j = n[isd] * p["koff0"] * np.exp(np.clip(Fe[isd] * p["dx_off"] / (n[isd] * kBT), -500, 500))
    nb = n[isb]
    b_j = (N - nb) * p["kon0"] * np.exp(
        np.clip(-Fe[isb] * p["dx_on"] / kBT, -500, 500)
    ) + np.maximum((p["lambda0"] + p["lambda1"] * Fe[isb]) * np.exp(-p["lambda2"] * Fe[isb]), 0.0)
    b_j = np.where(nb < N, b_j, 0.0)
    if np.any(d_j <= 0) or np.any(b_j <= 0):
        return -np.inf
    return float(ll + np.log(d_j).sum() + np.log(b_j).sum())
