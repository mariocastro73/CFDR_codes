"""MD-scale experimental-design study of CFDR (shared by scripts 34-37).

Observation model: the contact number n(t) of each constant-force run is seen in continuous
time (ideal frame rate). The likelihood then only needs the sufficient statistics per
(F, n): time spent T, births B and deaths D. A death from n=1 is an absorption; the run is
restarted at n0 so that every design uses its whole MD time budget.

Units are MD units: time ns, rates 1/ns, force pN, distance nm. N = 6 is treated as known
(structural contact count). The prior is the MD-scale prior of ``cfdr.md_infer`` with w = 1
and lambda2 <= 0.05 1/pN.

Parameter vector u = [log koff0, dx_off, log kon0, dx_on, lambda0, lambda1, lambda2].
"""

import numpy as np

from cfdr import md_infer as MI

KBT = 4.114  # pN nm
N = 6
L2MAX = 0.05  # 1/pN, MD-scale upper bound of lambda2 in the prior
PARAMS = ["koff0", "dx_off", "kon0", "dx_on", "lambda0", "lambda1", "lambda2"]

# MD-scale truth; lambda1 is varied by the scripts (0.1 or 0).
BASE = dict(koff0=1.7, dx_off=0.09, kon0=6.0, dx_on=0.03, lambda0=0.3, lambda1=0.1, lambda2=0.025)
# Catch-regime truth used by script 36 (tau(F) peaks at ~3 x tau(0) near 20 pN).
BASE_CATCH = dict(BASE, kon0=0.3, lambda0=0.1, lambda1=0.5)

# Design -> (forces in pN, initial contact numbers n0); the time budget is split equally.
#   A single F=99, n0=3 | B 6 forces 20..120, n0=3 | C 6 forces, n0=6
#   D 6 forces, n0 in {1,3,6} | E 12 forces 10..120, n0 in {1,3,6}
DESIGNS = {
    "A": ([99.0], [3]),
    "B": ([20, 40, 60, 80, 100, 120], [3]),
    "C": ([20, 40, 60, 80, 100, 120], [6]),
    "D": ([20, 40, 60, 80, 100, 120], [1, 3, 6]),
    "E": (list(np.linspace(10, 120, 12)), [1, 3, 6]),
}
NN = np.arange(N + 1)


def rates(F, p):
    """Birth and death rates at force F for n = 1..N (index i <-> n = i+1)."""
    n = NN[1:].astype(float)
    d = n * p["koff0"] * np.exp(F * p["dx_off"] / (n * KBT))
    lam = (p["lambda0"] + p["lambda1"] * F) * np.exp(-p["lambda2"] * F)
    b = (N - n) * p["kon0"] * np.exp(-F * p["dx_on"] / KBT) + lam
    b[-1] = 0.0
    return b, d


def lam(p, F):
    """Force-induced nucleation rate lambda(F); p may hold arrays of posterior draws."""
    return (p["lambda0"] + p["lambda1"] * F) * np.exp(-p["lambda2"] * F)


def birth_frac(p, F, n=3):
    """Fraction of births due to lambda at contact number n."""
    return lam(p, F) / (lam(p, F) + (N - n) * p["kon0"] * np.exp(-F * p["dx_on"] / KBT))


def draws_to_p(ch):
    """Posterior draws (rows of u) -> dict of natural-scale parameter arrays."""
    return dict(
        koff0=np.exp(ch[:, 0]),
        dx_off=ch[:, 1],
        kon0=np.exp(ch[:, 2]),
        dx_on=ch[:, 3],
        lambda0=ch[:, 4],
        lambda1=ch[:, 5],
        lambda2=ch[:, 6],
    )


def simulate(design, p, rng, total_ns):
    """Gillespie runs of a design; returns cells (F, T, B, D) of sufficient statistics."""
    Fs, n0s = DESIGNS[design]
    cells = []
    for F in Fs:
        b, d = rates(F, p)
        for n0 in n0s:
            T_budget = total_ns / len(Fs) / len(n0s)
            T = np.zeros(N)
            B = np.zeros(N)
            D = np.zeros(N)
            t = 0.0
            n = n0
            while True:
                r = b[n - 1] + d[n - 1]
                dt = rng.exponential(1 / r)
                if t + dt >= T_budget:
                    T[n - 1] += T_budget - t
                    break
                t += dt
                T[n - 1] += dt
                if rng.random() < b[n - 1] / r:
                    B[n - 1] += 1
                    n += 1
                else:
                    D[n - 1] += 1
                    n -= 1
                    if n == 0:
                        n = n0  # absorption: a new run starts
            cells.append((F, T, B, D))
    return cells


def n_events(cells):
    return int(sum(B.sum() + D.sum() for _, _, B, D in cells))


def loglik(u, cells):
    """Continuous-time Markov-chain log likelihood from the sufficient statistics."""
    p = MI.to_p(u)
    ll = 0.0
    for F, T, B, D in cells:
        b, d = rates(F, p)
        m = b > 0
        ll += np.sum(B[m] * np.log(b[m])) + np.sum(D * np.log(d)) - np.sum((b + d) * T)
        if np.any(B[~m] > 0):
            return -np.inf
    return ll


def amh(cells, seed, n_iter):
    """Adaptive random-walk Metropolis; returns the second half of the chain (n_iter//2 x 7).

    The proposal scale targets 25% acceptance and the covariance is re-estimated every
    400 iterations from the second half of the chain so far; adaptation stops at n_iter//2.
    """
    MI.L2MAX = L2MAX  # md_infer's prior reads this module global

    def lpf(u):
        lp = MI.log_prior(u, 1, 1.0)
        return lp + loglik(u, cells) if np.isfinite(lp) else -np.inf

    rng = np.random.default_rng(seed)
    d = 7
    u = MI.prior_draw(rng, 1, 1.0)
    lp = lpf(u)
    while not np.isfinite(lp):
        u = MI.prior_draw(rng, 1, 1.0)
        lp = lpf(u)
    ch = np.empty((n_iter, d))
    C = np.diag([0.3, 0.02, 0.3, 0.02, 0.1, 0.01, 0.1]) ** 2
    scale = 2.38**2 / d
    blk = 0
    L = np.linalg.cholesky(C)
    for i in range(n_iter):
        if i < n_iter // 2 and i > 0 and i % 100 == 0:
            scale *= np.exp(np.clip(blk / 100 - 0.25, -0.2, 0.2) * 2)
            blk = 0
            if i >= 400 and i % 400 == 0:
                C = np.cov(ch[i // 2 : i].T) + 1e-10 * np.eye(d)
            L = np.linalg.cholesky(scale * C + 1e-14 * np.eye(d))
        pr = u + L @ rng.standard_normal(d)
        lq = lpf(pr)
        if np.log(rng.random()) < lq - lp:
            u, lp = pr, lq
            blk += 1
        ch[i] = u
    return ch[n_iter // 2 :]
