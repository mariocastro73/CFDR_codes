"""Adaptive Metropolis on the MD frame likelihood, for one or several systems.

The priors are assumptions for the MD scale (ns, ~100 pN), not the experimental ones; ``w``
scales their widths (prior-sensitivity runs).

Internal parameter vector ``u = [log koff0, dx_off, log kon0, dx_on]`` (shared by all systems)
followed by one ``[lambda0, lambda1, lambda2]`` block per system. Units: koff0, kon0, lambda0 in
1/ns; dx_off, dx_on in nm; lambda1 in 1/(ns pN); lambda2 in 1/pN. N is marginalised
independently for each system (truncated Poisson prior, see ``cfdr.md_frame``).

``L2MAX`` (upper bound of the uniform lambda2 prior) is a module global because the samplers run in
forked worker processes: ``run_fit`` sets it before creating the Pool, and scripts that call
``amh`` directly from their own workers set ``md_infer.L2MAX`` inside the worker.
"""

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp

from cfdr import md_data as MD
from cfdr import md_frame as MF
from cfdr import rates as R
from cfdr.ramp_inference import rhat

SHARED = ["koff0", "dx_off", "kon0", "dx_on"]
LAM = ["lambda0", "lambda1", "lambda2"]
PN = SHARED + LAM  # single-system parameter names
DX0 = 0.2  # nm, upper bound of dx at w=1: keeps dx*F/kBT <~ 5 at 100 pN
L2MAX = 1.0  # 1/pN, upper bound of lambda2: 1.0 experimental scale, 0.05 MD scale (lambda2*F ~ 1-5)
F_REF = 99.0  # pN, reference force for effective rates (catch plateau force)
F_GRID = np.arange(0.0, 151.0, 10.0)  # pN, forces at which effective rates are also tabulated
UNITS = dict(
    koff0="per_ns",
    dx_off="nm",
    kon0="per_ns",
    dx_on="nm",
    lambda0="per_ns",
    lambda1="per_ns_per_pN",
    lambda2="per_pN",
    N="",
)


def names(K):
    """Parameter names of the internal vector for K systems (lambda blocks suffixed _k if K > 1)."""
    return SHARED + (LAM if K == 1 else [f"{lam}_{k}" for k in range(K) for lam in LAM])


def to_p(u, k=0):
    """Rate-parameter dict of system k from the internal vector u (log koff0, log kon0)."""
    b = 4 + 3 * k
    return dict(
        koff0=np.exp(u[0]),
        dx_off=u[1],
        kon0=np.exp(u[2]),
        dx_on=u[3],
        lambda0=u[b],
        lambda1=u[b + 1],
        lambda2=u[b + 2],
    )


def phys_to_p(v, k=0):
    """Rate-parameter dict of system k from a vector already in physical units (koff0, kon0)."""
    b = 4 + 3 * k
    return dict(
        koff0=v[0],
        dx_off=v[1],
        kon0=v[2],
        dx_on=v[3],
        lambda0=v[b],
        lambda1=v[b + 1],
        lambda2=v[b + 2],
    )


def log_prior(u, K, w):
    dxm = DX0 * w
    if not (0.001 <= u[1] <= dxm and 0.001 <= u[3] <= dxm):
        return -np.inf
    lp = stats.norm.logpdf(u[0], 0, 2 * w) + stats.norm.logpdf(u[2], -1, 2 * w)
    for k in range(K):
        b = 4 + 3 * k
        if not (u[b] >= 0 and u[b + 1] >= 0 and 0.001 <= u[b + 2] <= L2MAX):
            return -np.inf
        lp += stats.halfnorm.logpdf(u[b], scale=1.0 * w) + stats.halfnorm.logpdf(
            u[b + 1], scale=0.1 * w
        )
    return lp


def prior_draw(rng, K, w):
    """One draw of the internal vector u from the prior (K lambda blocks, width factor w)."""
    u = [
        rng.normal(0, 2 * w),
        rng.uniform(0.001, DX0 * w),
        rng.normal(-1, 2 * w),
        rng.uniform(0.001, DX0 * w),
    ]
    for _ in range(K):
        u += [abs(rng.normal(0, 1.0 * w)), abs(rng.normal(0, 0.1 * w)), rng.uniform(0.001, L2MAX)]
    return np.array(u)


def log_post(u, systems, w):
    """Log posterior; systems = [dict(trajs=[(n, Fbar), ...], dt=ns), ...]."""
    K = len(systems)
    lp = log_prior(u, K, w)
    if not np.isfinite(lp):
        return -np.inf
    for k, s in enumerate(systems):
        ll = MF.marginal_loglik_multi(s["trajs"], s["dt"], to_p(u, k))
        if not np.isfinite(ll):
            return -np.inf
        lp += ll
    return lp


def amh(systems, w, seed, n_iter):
    """Adaptive random-walk Metropolis started from a prior draw.

    The proposal scale is tuned every 100 iterations and the covariance re-estimated every 400
    during the first half, which is discarded. Returns the second half of the chain on the
    internal scale (columns 0 and 2 are log koff0 and log kon0).
    """
    rng = np.random.default_rng(seed)
    K = len(systems)
    d = 4 + 3 * K
    u = prior_draw(rng, K, w)
    lp = log_post(u, systems, w)
    while not np.isfinite(lp):
        u = prior_draw(rng, K, w)
        lp = log_post(u, systems, w)
    ch = np.empty((n_iter, d))
    C = np.diag([0.3, 0.02, 0.3, 0.02] + [0.1, 0.01, 0.1] * K) ** 2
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
        lpp = log_post(prop, systems, w)
        if np.log(rng.random()) < lpp - lp:
            u, lp = prop, lpp
            blk += 1
        ch[i] = u
    return ch[n_iter // 2 :]


def eff_rates(p, N, F=F_REF, ns=(2, 3, 4)):
    """Death d_n and birth b_n (1/ns) at force F; NaN unless n <= N (d_n) or n < N (b_n)."""
    out = {}
    for n in ns:
        out[f"d{n}"] = (
            float(R.death_rate(n, F, N, p["koff0"], p["dx_off"], MF.KBT)) if n <= N else np.nan
        )
        out[f"b{n}"] = (
            float(
                R.birth_rate(
                    n,
                    F,
                    N,
                    p["kon0"],
                    p["dx_on"],
                    MF.KBT,
                    p["lambda0"],
                    p["lambda1"],
                    p["lambda2"],
                )
            )
            if n < N
            else np.nan
        )
    return out


def _eff_summary(rows):
    keys = rows[0].keys()
    return {k: np.nanpercentile([r[k] for r in rows], [5, 50, 95]).tolist() for k in keys}


def _eff_table(draws, system, source):
    """Tidy table of effective-rate quantiles over F_GRID and F_REF for (p, N) draws."""
    out = []
    for F in np.append(F_GRID, F_REF):
        rows = [eff_rates(p, N, F) for p, N in draws]
        for key, (q05, med, q95) in _eff_summary(rows).items():
            out.append(
                dict(
                    system=system,
                    source=source,
                    force_pN=F,
                    rate=dict(d="death", b="birth")[key[0]],
                    n=int(key[1:]),
                    q05_per_ns=q05,
                    median_per_ns=med,
                    q95_per_ns=q95,
                )
            )
    return out


def run_fit(
    name,
    specs,
    n_iter=10000,
    n_chains=4,
    seed=1,
    w=1.0,
    n_eff=300,
    l2max=1.0,
    outdir=None,
    n_procs=None,
):
    """Fit one or several MD systems and write the results to ``outdir``.

    specs = [(case, force_kind), ...]: one lambda block per spec, rate parameters shared.
    Chains run in parallel in a Pool of ``n_procs`` processes (default n_chains); run with
    OMP_NUM_THREADS=1 to avoid BLAS oversubscription. Files written (prefix ``name``):

    - ``.json``: medians, 90% intervals, Rhat, force fits, effective-rate quantiles at F_REF.
    - ``_chains.npz``: pooled chains (physical units) thinned by 20.
    - ``_summary.csv``: parameter, system, unit, q05, median, q95, mean, sd, rhat; includes N per
      system, sampled from p(N | theta, data) for n_eff posterior draws (rhat NaN).
    - ``_draws.csv``: the same thinned draws as the npz plus a chain index, one column per
      parameter with units (joint fits: lambda columns include the system name).
    - ``_N_posterior.csv``: system, N, posterior fraction, prior probability.
    - ``_eff_rates.csv``: posterior and prior quantiles of d_n, b_n (n=2,3,4) vs force.
    """
    global L2MAX
    L2MAX = l2max  # must be set before the Pool forks
    outdir = Path(outdir) if outdir is not None else Path.cwd()
    outdir.mkdir(parents=True, exist_ok=True)
    systems, info = [], []
    for case, kind in specs:
        D = MD.load(case)
        Ff, fp = MD.force_model(D, kind)
        systems.append(dict(trajs=[(D["n"], MD.step_forces(D, Ff))], dt=D["dt"]))
        info.append(dict(case=case, **fp, frames=len(D["n"]), n0=int(D["n"][0])))
    K = len(systems)
    nm = names(K)
    print(f"[{name}] w={w} l2max={l2max} systems={info}")
    with Pool(n_procs or n_chains) as pool:
        chs = pool.starmap(amh, [(systems, w, seed + c, n_iter) for c in range(n_chains)])
    rh = rhat(chs)  # on the internal (log) scale
    for ch in chs:
        ch[:, 0] = np.exp(ch[:, 0])
        ch[:, 2] = np.exp(ch[:, 2])
    a = np.vstack(chs)
    lo, med, hi = np.percentile(a, [5, 50, 95], 0)
    for j, n_ in enumerate(nm):
        print(f"  {n_:9s} med={med[j]:.4g}  90%=[{lo[j]:.4g},{hi[j]:.4g}]  Rhat={rh[j]:.3f}")

    # Effective rates and N: posterior draws of theta with N ~ p(N | theta, data), and prior draws.
    rng = np.random.default_rng(seed + 999)
    idx = rng.choice(len(a), n_eff, replace=False)
    eff, eff_rows, n_rows, n_summary = {}, [], [], []
    for k, s in enumerate(systems):
        sys_name = f"{info[k]['case']}_{info[k].get('kind')}"
        post, pri = [], []
        for i in idx:
            p = phys_to_p(a[i], k)
            Ns, lp, ll = MF.loglik_by_N(s["trajs"], s["dt"], p)
            pr = np.exp(lp + ll - logsumexp(lp + ll))
            post.append((p, int(rng.choice(Ns, p=pr))))
        Ns = np.arange(max(int(s["trajs"][0][0].max()), 1), MF.NMAX + 1)
        lpN = np.array([MF.log_prior_N(N) for N in Ns])
        lpN -= logsumexp(lpN)
        for _ in range(n_eff):
            u = prior_draw(rng, K, w)
            pri.append((to_p(u, k), int(rng.choice(Ns, p=np.exp(lpN)))))
        eff[sys_name] = dict(
            post=_eff_summary([eff_rates(p, N) for p, N in post]),
            prior=_eff_summary([eff_rates(p, N) for p, N in pri]),
        )
        eff_rows += _eff_table(post, sys_name, "posterior") + _eff_table(pri, sys_name, "prior")
        Npost = np.array([N for _, N in post])
        for N, lpn in zip(Ns, lpN, strict=True):
            n_rows.append(
                dict(
                    system=sys_name,
                    N=int(N),
                    posterior_frac=float((Npost == N).mean()),
                    prior_prob=float(np.exp(lpn)),
                )
            )
        q05, qmed, q95 = np.percentile(Npost, [5, 50, 95])
        n_summary.append(
            dict(
                parameter="N",
                system=sys_name,
                unit="",
                q05=q05,
                median=qmed,
                q95=q95,
                mean=Npost.mean(),
                sd=Npost.std(ddof=1),
                rhat=np.nan,
            )
        )

    json.dump(
        dict(
            name=name,
            w=w,
            l2max=l2max,
            systems=info,
            n_iter=n_iter,
            med=med.tolist(),
            lo=lo.tolist(),
            hi=hi.tolist(),
            params=nm,
            rhat=rh.tolist(),
            eff_rates_F_ref=eff,
        ),
        open(outdir / f"{name}.json", "w"),
        default=float,
    )
    thin = a[::20]
    np.savez_compressed(outdir / f"{name}_chains.npz", chains=thin, params=nm)

    sys_names = [f"{d['case']}_{d.get('kind')}" for d in info]
    base = [p.rsplit("_", 1)[0] if K > 1 and p not in SHARED else p for p in nm]
    system = [
        "shared"
        if p in SHARED
        else (sys_names[int(p.rsplit("_", 1)[1])] if K > 1 else sys_names[0])
        for p in nm
    ]
    summary = pd.DataFrame(
        dict(
            parameter=base,
            system=system,
            unit=[UNITS[b] for b in base],
            q05=lo,
            median=med,
            q95=hi,
            mean=a.mean(0),
            sd=a.std(0, ddof=1),
            rhat=rh,
        )
    )
    summary = pd.concat([summary, pd.DataFrame(n_summary)], ignore_index=True)
    summary.to_csv(outdir / f"{name}_summary.csv", index=False)
    n_keep = len(chs[0])
    # Joint fits: lambda columns carry the system name, e.g. lambda1_catch_const_per_ns_per_pN.
    cols = [
        f"{b}_{UNITS[b]}" if K == 1 or s == "shared" else f"{b}_{s}_{UNITS[b]}"
        for b, s in zip(base, system, strict=True)
    ]
    draws = pd.DataFrame(thin, columns=cols)
    draws.insert(0, "chain", np.arange(len(a))[::20] // n_keep)
    draws.to_csv(outdir / f"{name}_draws.csv", index=False)
    pd.DataFrame(n_rows).to_csv(outdir / f"{name}_N_posterior.csv", index=False)
    pd.DataFrame(eff_rows).to_csv(outdir / f"{name}_eff_rates.csv", index=False)
    return dict(med=med, lo=lo, hi=hi, rhat=rh, eff=eff)


def run(case, kind, name, n_iter=10000, n_chains=4, seed=1, w=1.0, outdir=None, n_procs=None):
    """Single-system fit with the default (experimental-scale) lambda2 prior, l2max=1."""
    return run_fit(name, [(case, kind)], n_iter, n_chains, seed, w, outdir=outdir, n_procs=n_procs)
