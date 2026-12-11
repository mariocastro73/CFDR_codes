"""Frame-level CFDR likelihood for a noise-free n(t) observed on a time grid.

The path between frames is hidden, so L = prod_i P(n_{i+1} | n_i) with P = expm(M(Fbar_i) dt),
where Fbar_i is the mean force over step i. N is marginalised over {max(n), ..., NMAX} with a
truncated Poisson(5) prior. Units: pN, ns, nm. State 0 is absorbing and kept as the final frame.
"""

import numpy as np
from scipy.linalg import expm
from scipy.special import gammaln, logsumexp

from cfdr.ramp import gen_matrix

KBT = 4.114
NMAX = 10


def frame_loglik(n, Fbar, dt, p, N, kBT=KBT):
    """Sum of log P(n_{i+1} | n_i) for states n (length m+1), step forces Fbar (length m), dt [ns].

    Returns -inf if a transition is impossible or n exceeds N.
    """
    n = np.asarray(n)
    Fbar = np.asarray(Fbar, float)
    if n.max() > N:
        return -np.inf
    if np.allclose(Fbar, Fbar[0]):
        P = [expm(gen_matrix(Fbar[0], N, p, kBT) * dt)] * len(
            Fbar
        )  # constant F needs a single expm
        pr = np.array([P[0][b, a] for a, b in zip(n[:-1], n[1:], strict=False)])
    else:
        Ms = np.stack([gen_matrix(F, N, p, kBT) * dt for F in Fbar])
        Ps = expm(Ms)
        pr = Ps[np.arange(len(Fbar)), n[1:], n[:-1]]
    if (pr <= 0).any():
        return -np.inf
    return float(np.log(pr).sum())


def log_prior_N(N, mu=5.0):
    """Log Poisson(mu) mass of N; renormalised over the allowed N range by the callers."""
    return N * np.log(mu) - mu - gammaln(N + 1)


def marginal_loglik(n, Fbar, dt, p, kBT=KBT, Nmax=NMAX):
    """Log-likelihood of one trajectory with N marginalised."""
    Ns = np.arange(max(int(np.max(n)), 1), Nmax + 1)
    lp = np.array([log_prior_N(N) for N in Ns])
    lp -= logsumexp(lp)
    ll = np.array([frame_loglik(n, Fbar, dt, p, N, kBT) for N in Ns])
    return float(logsumexp(lp + ll))


def marginal_loglik_multi(trajs, dt, p, kBT=KBT, Nmax=NMAX):
    """Log-likelihood of trajs = [(n, Fbar), ...] sharing one N, with N marginalised."""
    Ns = np.arange(max(int(max(np.max(n) for n, _ in trajs)), 1), Nmax + 1)
    lp = np.array([log_prior_N(N) for N in Ns])
    lp -= logsumexp(lp)
    ll = np.array([sum(frame_loglik(n, F, dt, p, N, kBT) for n, F in trajs) for N in Ns])
    return float(logsumexp(lp + ll))


def loglik_by_N(trajs, dt, p, kBT=KBT, Nmax=NMAX):
    """Ns, normalised log prior(N) and log-likelihood(N) for trajs, to sample p(N | theta, data)."""
    Ns = np.arange(max(int(max(np.max(n) for n, _ in trajs)), 1), Nmax + 1)
    lp = np.array([log_prior_N(N) for N in Ns])
    lp -= logsumexp(lp)
    ll = np.array([sum(frame_loglik(n, F, dt, p, N, kBT) for n, F in trajs) for N in Ns])
    return Ns, lp, ll
