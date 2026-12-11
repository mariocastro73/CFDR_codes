"""Synthetic study of the paper design under different force protocols.

Protocols: constant force, linear ramp F = k t, saturating F = F_inf (1 - exp(-t/TAU_F)).
Same truth and priors (configs/inference.yaml) as the paper; N ~ Poisson(5) truncated to
1..10, n0 = 5; 10 trajectories x 9 conditions = 90 trajectories per dataset.
Likelihood: exact path likelihood (cfdr.ramp.ramp_loglik). Non-linear F(t) is handled by
splitting intervals into sub-intervals on which F is taken as linear (``refine``); N is
marginalised exactly.
Units: pN, nm, s; KBT in pN nm.
"""

import math

import numpy as np
from scipy import stats
from scipy.special import logsumexp

from cfdr.ramp import PN, concat, ramp_loglik, simulate_ramp
from cfdr.ramp_inference import rhat, to_phys  # noqa: F401  (re-exported for the scripts)

KBT, N_TRUE, N0 = 4.114, 5, 5
TRUE = dict(koff0=0.1, dx_off=0.5, kon0=0.02, dx_on=0.2, lambda0=0.0, lambda1=0.08, lambda2=0.08)
CONDS = dict(
    const=[0, 2, 5, 10, 15, 20, 30, 40, 60],  # F, pN
    ramp=[float(x) for x in np.geomspace(0.03, 10, 9)],  # loading rate k, pN/s; cut at FMAX
    sat=[1, 2, 5, 10, 15, 20, 30, 40, 60],  # F_inf, pN
)
TAU_F, FMAX, TMAX, N_PER = 3.0, 60.0, 200.0, 10
NS = np.arange(1, 11)
LOGPN = stats.poisson.logpmf(NS, 5)
LOGPN -= logsumexp(LOGPN)


def Ffun(proto, c):
    """Force protocol F(t) for condition value c."""
    if proto == "const":
        return lambda t: c + 0.0 * t
    if proto == "ramp":
        return lambda t: c * t
    if proto == "sat":
        return lambda t: c * (1.0 - np.exp(-np.asarray(t) / TAU_F))
    raise ValueError(proto)


def tmax(proto, c):
    """Observation window: ramps stop at FMAX, the other protocols at TMAX."""
    return FMAX / c if proto == "ramp" else TMAX


def make_data(proto, seed, n_per=N_PER, p=TRUE):
    """Simulate one dataset.

    Returns D (interval arrays), cond (condition index per trajectory), life (absorption
    time, nan if censored) and fs (force at absorption, nan if censored).
    """
    rng = np.random.default_rng(seed)
    parts = []
    for c in CONDS[proto]:
        parts.append(
            simulate_ramp(
                0.0, 0.0, n_per, N_TRUE, N0, p, KBT, tmax(proto, c), rng, Ffun=Ffun(proto, c)
            )
        )
    D = concat(parts)
    nt = int(D["traj"].max()) + 1
    cond = np.repeat(np.arange(len(CONDS[proto])), n_per)
    last = {}
    for i in range(len(D["n"])):
        last[D["traj"][i]] = i
    life = np.full(nt, np.nan)
    fs = np.full(nt, np.nan)
    for t, i in last.items():
        if D["evt"][i] == 0 and D["n"][i] == 1:
            life[t] = D["te"][i]
            fs[t] = D["Fe"][i]
    return D, cond, life, fs


def refine(D, proto, cond, delta=0.3, t_cut=30.0):
    """Split intervals at multiples of delta (for t < t_cut) when F(t) is non-linear.

    Only the saturating protocol needs it; beyond t_cut = 10 TAU_F the force is flat.
    Non-final pieces of an interval get evt = 2 (no event), so the likelihood is unchanged
    apart from the piecewise-linear approximation of F.
    """
    if proto != "sat":
        return D
    out = {c: [] for c in ("traj", "n", "ts", "te", "Fs", "Fe", "evt")}
    for i in range(len(D["n"])):
        a, b = D["ts"][i], D["te"][i]
        Finf = CONDS["sat"][cond[int(D["traj"][i])]]
        grid = np.arange(math.floor(a / delta) * delta + delta, min(b, t_cut), delta)
        pts = np.concatenate([[a], grid[grid > a], [b]])
        F = Finf * (1 - np.exp(-pts / TAU_F))
        F[0], F[-1] = D["Fs"][i], D["Fe"][i]
        for j in range(len(pts) - 1):
            last = j == len(pts) - 2
            for k, v in (
                ("traj", D["traj"][i]),
                ("n", D["n"][i]),
                ("ts", pts[j]),
                ("te", pts[j + 1]),
                ("Fs", F[j]),
                ("Fe", F[j + 1]),
                ("evt", D["evt"][i] if last else 2),
            ):
                out[k].append(v)
    R = {k: np.asarray(v) for k, v in out.items()}
    R["dur"] = R["te"] - R["ts"]
    return R


def loglik_N(D, p):
    """log p(data | theta, N) + log p(N) for N in NS (-inf when N < max observed n)."""
    nmax = int(D["n"].max())
    out = np.full(len(NS), -np.inf)
    for j, N in enumerate(NS):
        if N >= nmax:
            out[j] = ramp_loglik(D, p, int(N), KBT) + LOGPN[j]
    return out


def log_post(u, D):
    """Log posterior of u = (log koff0, dx_off, log kon0, dx_on, lambda0..2), N marginalised."""
    koff0, dx_off, kon0, dx_on, l0, l1, l2 = (
        np.exp(u[0]),
        u[1],
        np.exp(u[2]),
        u[3],
        u[4],
        u[5],
        u[6],
    )
    if not (
        0.01 <= dx_off <= 2 and 0.01 <= dx_on <= 2 and l0 >= 0 and l1 >= 0 and 0.001 <= l2 <= 1
    ):
        return -np.inf
    lp = (
        stats.norm.logpdf(u[0], -2.3, 1.0)
        + stats.norm.logpdf(u[2], -4.0, 1.5)
        + stats.halfnorm.logpdf(l0, scale=0.5)
        + stats.halfnorm.logpdf(l1, scale=0.5)
    )
    ll = logsumexp(
        loglik_N(
            D,
            dict(
                koff0=koff0,
                dx_off=dx_off,
                kon0=kon0,
                dx_on=dx_on,
                lambda0=l0,
                lambda1=l1,
                lambda2=l2,
            ),
        )
    )
    return lp + ll if np.isfinite(ll) else -np.inf


def prior_draw(rng):
    """One draw of u from the prior."""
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


def amh(D, seed, n_iter, u0=None, log_post_fn=None):
    """Adaptive random-walk Metropolis (same scheme as cfdr.ramp_inference.amh).

    log_post_fn(u, D) defaults to this module's ``log_post`` (n(t) likelihood); the
    lifetimes-only fit passes its own posterior. Starts from u0, or from a prior draw.
    Returns the kept second half of the chain in u coordinates (log koff0, log kon0).
    """
    lpf = log_post if log_post_fn is None else log_post_fn
    rng = np.random.default_rng(seed)
    d = 7
    u = prior_draw(rng) if u0 is None else u0.copy()
    lp = lpf(u, D)
    while not np.isfinite(lp):
        u = prior_draw(rng)
        lp = lpf(u, D)
    ch = np.empty((n_iter, d))
    C = np.diag([0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05]) ** 2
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
        prop = u + L @ rng.standard_normal(d)
        lpp = lpf(prop, D)
        if np.log(rng.random()) < lpp - lp:
            u, lp = prop, lpp
            blk += 1
        ch[i] = u
    return ch[n_iter // 2 :]


def draw_N(D, theta, rng):
    """Draw N from p(N | theta, data) for one physical-parameter vector theta (order PN)."""
    w = loglik_N(D, dict(zip(PN, theta, strict=True)))
    w = np.exp(w - logsumexp(w))
    return int(rng.choice(NS, p=w))


def csv_to_D(df):
    """Trajectory CSV (cfdr.io format) -> interval dict.

    Trajectory ids restart at every force, so the force rank is folded into the id.
    """
    ev = df["event_type"].map({"death": 0, "birth": 1, "censored": 2}).values
    return dict(
        traj=df["trajectory_id"].values
        + 1000 * (df["force_value"].rank(method="dense").values.astype(int)),
        n=df["n_start"].values,
        ts=df["time_start"].values,
        te=df["time_end"].values,
        Fs=df["F_start"].values,
        Fe=df["F_end"].values,
        evt=ev,
        dur=df["duration"].values,
    )
