"""Sliding-rebinding model (Lou-Zhu, N = 2) with the bond number n(t) observed: simulator and
exact path likelihood.

Observable n(t) = number of bound pairs: p11 -> 2, p10 and p01 -> 1, p00 -> 0. Because p10 and
p01 cannot be told apart from n(t), each n = 1 sojourn is handled with a hidden-state forward
algorithm on the 2x2 sub-generator over (p10, p01); a time-dependent F is handled with K
midpoint sub-steps per interval.

Interval format as in cfdr.ramp: traj, n (at the start of the interval), ts, te, Fs, Fe,
evt (0: n decreases, 1: n increases, 2: censored), dur. Parameters th as in cfdr.lifetime_sr.
"""

import numpy as np
from scipy.linalg import expm

from cfdr import lifetime_sr as SR
from cfdr import protocols as P
from cfdr.lifetime_lik import KBT

N_OF_STATE = (2, 1, 1, 0)  # observed n for states (p11, p10, p01, p00)
FIELDS = ("traj", "n", "ts", "te", "Fs", "Fe", "evt")


def simulate(th, proto, n_per, seed):
    """Simulate n_per SR trajectories per condition of protocol `proto` by exact thinning
    (rate bound taken from a force grid). Trajectories start in p11 (n = 2).
    Returns (D, cond): interval dict and condition index per trajectory."""
    rng = np.random.default_rng(seed)
    out = {c: [] for c in FIELDS}
    cond = []
    Fg = np.linspace(0, P.FMAX + 1, 400)
    Mg = SR.gen(Fg, th)
    bound = 1.05 * np.max(-np.einsum("kii->ki", Mg))
    tid = 0
    for k, c in enumerate(P.CONDS[proto]):
        Ff = P.Ffun(proto, c)
        tm = P.tmax(proto, c)
        for _ in range(n_per):
            s = 0
            t = 0.0
            tl = 0.0  # start of the current interval of constant n
            cond.append(k)
            while True:
                t += rng.exponential(1 / bound)
                if t >= tm:
                    row = (tid, 2 if s == 0 else 1, tl, tm, float(Ff(tl)), float(Ff(tm)), 2)
                    for key, v in zip(FIELDS, row, strict=True):
                        out[key].append(v)
                    break
                M = SR.gen(float(Ff(t)), th)
                r = rng.random() * bound
                col = M[:, s].copy()
                col[s] = 0
                if r >= -M[s, s]:
                    continue  # thinning: rejected candidate event
                s_new = int(np.searchsorted(np.cumsum(col), rng.random() * col.sum()))
                n_old, n_new = N_OF_STATE[s], N_OF_STATE[s_new]
                if n_new != n_old:
                    evt = 0 if n_new < n_old else 1
                    row = (tid, n_old, tl, t, float(Ff(tl)), float(Ff(t)), evt)
                    for key, v in zip(FIELDS, row, strict=True):
                        out[key].append(v)
                    tl = t
                s = s_new
                if s == 3:
                    break
            tid += 1
    D = {k: np.asarray(v) for k, v in out.items()}
    D["dur"] = D["te"] - D["ts"]
    return D, np.array(cond)


def loglik(th, D, cond, proto, K=24):
    """Exact path log-likelihood of the n(t) intervals D (K sub-steps per n = 1 interval)."""
    if np.any(th < SR.LO) or np.any(th > SR.HI):
        return -np.inf
    Fn = [P.Ffun(proto, c) for c in P.CONDS[proto]]
    n = D["n"]
    n_int = len(n)
    ci = cond[D["traj"].astype(int)]
    u = (np.arange(K) + 0.5) / K
    tt = D["ts"][:, None] + D["dur"][:, None] * u[None]
    Fm = np.array([Fn[ci[i]](tt[i]) for i in range(n_int)])  # force at sub-step midpoints
    h = (D["dur"] / K)[:, None, None, None]
    k11, k12 = np.exp(th[0]), np.exp(th[3])
    k1 = np.exp(th[1] + th[2] * Fm / KBT)
    k2 = 2 * np.exp(th[1] + th[2] * Fm / (2 * KBT))
    pn = np.where(Fm >= th[4], 1.0, np.sin(np.pi * np.clip(Fm, 0, th[4]) / (2 * th[4])))
    # Sub-generator over (p10, p01); leaving towards p11 or p00 ends the n = 1 sojourn.
    A = np.zeros((n_int, K, 2, 2))
    A[..., 0, 0] = -2 * (k11 + k1)
    A[..., 1, 0] = 2 * pn * k1
    A[..., 1, 1] = -(k12 + k1)
    E = expm(A * h)
    H2 = (k2 * (D["dur"] / K)[:, None]).sum(1)  # integrated hazard of leaving p11 (n = 2)
    FeV = D["Fe"]
    k1e = np.exp(th[1] + th[2] * FeV / KBT)
    k2e = 2 * np.exp(th[1] + th[2] * FeV / (2 * KBT))
    pne = np.where(FeV >= th[4], 1.0, np.sin(np.pi * np.clip(FeV, 0, th[4]) / (2 * th[4])))
    exit0 = np.stack([2 * (1 - pne) * k1e, k1e], 1)  # rates to p00 from (p10, p01)
    birth = np.array([2 * k11, k12])  # rates to p11 from (p10, p01)
    ev = D["evt"]
    m2 = n == 2
    m1 = n == 1
    # n = 2 sojourns: p11 -> p10 is the only exit.
    ll = -H2[m2].sum() + np.log(k2e[m2 & (ev == 0)]).sum()
    # Every n = 1 sojourn starts in p10, since p11 can only go to p10.
    v = np.zeros((n_int, 2))
    v[:, 0] = 1.0
    for k in range(K):
        v = np.einsum("iab,ib->ia", E[:, k], v)
    f = np.where(ev == 0, (v * exit0).sum(1), np.where(ev == 1, (v * birth).sum(1), v.sum(1)))[m1]
    if not np.all(f > 0):
        return -np.inf
    return float(ll + np.log(f).sum())
