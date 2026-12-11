"""Parameter recovery from synthetic ramp / constant-force / mixed trajectories.

The full n(t) and F(t) are observed; N, n0 and kBT are fixed at their true values.
Sampler: numpy-only adaptive random-walk Metropolis (``amh``) on
u = (log koff0, dx_off, log kon0, dx_on, lambda0, lambda1, lambda2).

The recovery study itself (replicates, pool, CSV output) is scripts/11_ramp_recovery.py;
the constant-force design study is scripts/10_constant_force_designs.py.
Units: pN, nm, s; KBT in pN nm.
"""

import numpy as np
import pandas as pd
from scipy import stats

from cfdr.ramp import PN, concat, ramp_loglik, simulate_ramp

KBT, N, N0 = 4.114, 5, 5
TRUE = dict(koff0=0.1, dx_off=0.5, kon0=0.02, dx_on=0.2, lambda0=0.0, lambda1=0.08, lambda2=0.08)
FORCES = [0, 2, 5, 10, 15, 20, 30, 40, 60]  # constant-force design, pN
KS = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]  # loading rates of the ramp design, pN/s
FMAX = 60.0  # ramps are stopped (censored) at this force, pN
DESIGNS = ("const", "ramp", "mixed")
UNITS = dict(
    koff0="per_s",
    dx_off="nm",
    kon0="per_s",
    dx_on="nm",
    lambda0="per_s",
    lambda1="per_s_per_pN",
    lambda2="per_pN",
)


def make_data(design, rng):
    """Simulate one dataset: 'const' 20 traj x 9 forces, 'ramp' 30 x 6 rates, 'mixed' half each."""
    parts = []

    def const(nrep):
        for F in FORCES:
            parts.append(
                simulate_ramp(
                    0.0, F, nrep, N, N0, TRUE, KBT, 200.0, rng, Ffun=lambda t, F=F: F + 0 * t
                )
            )

    def ramp(nrep):
        for k in KS:
            parts.append(simulate_ramp(k, 0.0, nrep, N, N0, TRUE, KBT, FMAX / k, rng))

    if design == "const":
        const(20)
    elif design == "ramp":
        ramp(30)
    elif design == "mixed":
        const(10)
        ramp(15)
    return concat(parts)


def log_post(u, D):
    """Log posterior of u given the interval data D (priors as configs/inference.yaml)."""
    koff0, dx_off, kon0, dx_on = np.exp(u[0]), u[1], np.exp(u[2]), u[3]
    l0, l1, l2 = u[4], u[5], u[6]
    if not (
        0.01 <= dx_off <= 2 and 0.01 <= dx_on <= 2 and l0 >= 0 and l1 >= 0 and 0.001 <= l2 <= 1
    ):
        return -np.inf
    # Normal priors on log koff0 and log kon0 are densities in u, so no Jacobian is needed.
    lp = (
        stats.norm.logpdf(u[0], -2.3, 1.0)
        + stats.norm.logpdf(u[2], -4.0, 1.5)
        + stats.halfnorm.logpdf(l0, scale=0.5)
        + stats.halfnorm.logpdf(l1, scale=0.5)
    )
    p = dict(koff0=koff0, dx_off=dx_off, kon0=kon0, dx_on=dx_on, lambda0=l0, lambda1=l1, lambda2=l2)
    ll = ramp_loglik(D, p, N, KBT)
    return lp + ll if np.isfinite(ll) else -np.inf


def prior_draw(rng):
    """One draw of u from the prior (uniform priors on dx_off, dx_on, lambda2)."""
    return np.array(
        [
            rng.normal(-2.3, 1),
            rng.uniform(0.01, 2),
            rng.normal(-4, 1.5),
            rng.uniform(0.01, 2),
            abs(rng.normal(0, 0.5)),
            abs(rng.normal(0, 0.5)),
            rng.uniform(0.001, 1),
        ]
    )


def amh(D, rng, n_iter, u0):
    """Adaptive random-walk Metropolis.

    During the first half (burn-in, discarded) a global scale is tuned every 100 steps
    towards 25% acceptance and the proposal covariance is re-estimated every 400 steps from
    the recent half of the history. Returns the kept half of the chain and the acceptance
    rate over all iterations.
    """
    d = len(u0)
    u = u0.copy()
    lp = log_post(u, D)
    while not np.isfinite(lp):
        u = prior_draw(rng)
        lp = log_post(u, D)
    chain = np.empty((n_iter, d))
    C = np.diag([0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05]) ** 2
    scale = 2.38**2 / d
    acc = 0
    blk = 0
    L = np.linalg.cholesky(C)
    for i in range(n_iter):
        if i < n_iter // 2 and i > 0 and i % 100 == 0:
            rate = blk / 100.0
            blk = 0
            scale *= np.exp(np.clip(rate - 0.25, -0.2, 0.2) * 2)
            if i >= 400 and i % 400 == 0:
                C = np.cov(chain[i // 2 : i].T) + 1e-10 * np.eye(d)
            L = np.linalg.cholesky(scale * C + 1e-14 * np.eye(d))
        prop = u + L @ rng.standard_normal(d)
        lpp = log_post(prop, D)
        if np.log(rng.random()) < lpp - lp:
            u, lp = prop, lpp
            blk += 1
            acc += 1
        chain[i] = u
    return chain[n_iter // 2 :], acc / n_iter


def to_phys(ch):
    """Chain in u coordinates -> physical parameters (exponentiate koff0 and kon0)."""
    x = ch.copy()
    x[:, 0] = np.exp(x[:, 0])
    x[:, 2] = np.exp(x[:, 2])
    return x


def rhat(chains):
    """Gelman-Rubin potential scale reduction factor per parameter (no chain splitting)."""
    n = len(chains[0])
    out = []
    for j in range(chains[0].shape[1]):
        c = np.array([ch[:, j] for ch in chains])
        W = c.var(1, ddof=1).mean()
        B = n * c.mean(1).var(ddof=1)
        out.append(np.sqrt(((n - 1) / n * W + B / n) / W))
    return np.array(out)


def posterior_summary(draws, rh, true=TRUE):
    """Tidy summary of pooled physical-unit draws (n_draws, 7): one row per parameter."""
    lo, med, hi = np.percentile(draws, [5, 50, 95], 0)
    return pd.DataFrame(
        dict(
            parameter=PN,
            unit=[UNITS[k] for k in PN],
            true=[true[k] for k in PN],
            q05=lo,
            median=med,
            q95=hi,
            mean=draws.mean(0),
            sd=draws.std(0),
            rhat=rh,
        )
    )


def draws_table(chains, thin=20):
    """Thinned draws (every `thin`-th of each chain) with unit-suffixed columns."""
    rows = [
        pd.DataFrame(c[::thin], columns=[f"{k}_{UNITS[k]}" for k in PN]).assign(chain=j)
        for j, c in enumerate(chains)
    ]
    df = pd.concat(rows, ignore_index=True)
    return df[["chain"] + [f"{k}_{UNITS[k]}" for k in PN]]


def fit_replicate(args):
    """Simulate and fit one replicate (design, rep, n_iter) with two chains.

    The dataset seed depends only on rep, so the three designs of one replicate share it.
    Returns posterior 5/50/95% quantiles, mean, sd (physical units, both chains pooled),
    R-hat, the acceptance rate of the second chain and two posterior correlations.
    """
    design, rep, n_iter = args
    D = make_data(design, np.random.default_rng(10_000 + rep))
    chains = []
    for c in range(2):
        ch, ar = amh(
            D,
            np.random.default_rng(rep * 7 + c + 99),
            n_iter,
            prior_draw(np.random.default_rng(rep * 13 + c)),
        )
        chains.append(to_phys(ch))
    allc = np.vstack(chains)
    lo, med, hi = np.percentile(allc, [5, 50, 95], axis=0)
    return dict(
        design=design,
        rep=rep,
        n_traj=int(D["traj"].max() + 1),
        n_int=len(D["n"]),
        lo=lo.tolist(),
        med=med.tolist(),
        hi=hi.tolist(),
        sd=allc.std(0).tolist(),
        mean=allc.mean(0).tolist(),
        rhat=rhat(chains).tolist(),
        acc=ar,
        corr_kon_dxon=float(np.corrcoef(allc[:, 2], allc[:, 3])[0, 1]),
        corr_koff_dxoff=float(np.corrcoef(allc[:, 0], allc[:, 1])[0, 1]),
    )
