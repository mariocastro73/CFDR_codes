"""Shared maximum-likelihood machinery for the model cross-fits (scripts 28, 30, 31, 32).

Models compared on the same data:
- CFDR: 7 kinetic parameters, N profiled (no prior on N in ML), counted as k = 8.
- TSTP: two-state two-pathway model, 9 parameters (cfdr.lifetime_tstp).
- SR: sliding-rebinding (Lou-Zhu, N = 2), 5 parameters (cfdr.lifetime_sr, cfdr.sr_nt).

Every fit is a multi-start, two-stage Nelder-Mead (loose then tight tolerances). Infeasible
points get the objective value 1e9, so a start that never leaves the infeasible region
reports a log-likelihood of -1e9.
"""

import json

import numpy as np
from scipy.optimize import minimize

from cfdr import lifetime_lik as L
from cfdr import lifetime_sr as SR
from cfdr import lifetime_tstp as TS
from cfdr import protocols as P
from cfdr import sr_nt as NT
from cfdr.paths import synthetic_dataset
from cfdr.ramp import ramp_loglik

N_RANGE_NT = range(2, 11)  # N profiled over 2..10 in the n(t) fits (n0 = 2)
PENALTY = 1e9

# Named, unit-suffixed columns for the best-fit parameters of each model.
CFDR_COLS = [
    "koff0_per_s",
    "dx_off_nm",
    "kon0_per_s",
    "dx_on_nm",
    "lambda0_per_s",
    "lambda1_per_s_per_pN",
    "lambda2_per_pN",
]
TSTP_COLS = [
    "k10_per_s",
    "x10_nm",
    "k20_per_s",
    "x20_nm",
    "k12_per_s",
    "x12_nm",
    "k21_per_s",
    "x21_nm",
    "w",
]
SR_COLS = ["k11_per_s", "k10_per_s", "a_nm", "k12_per_s", "f0_pN"]
LOG_COLS = {"cfdr": (0, 2), "tstp": (0, 2, 4, 6), "sr": (0, 1, 3)}  # entries stored as logs
PARAM_COLS = {"cfdr": CFDR_COLS, "tstp": TSTP_COLS, "sr": SR_COLS}
N_PARAMS = {"cfdr": 8, "tstp": 9, "sr": 5}


def cfdr_params(u):
    """CFDR parameter dict from the optimisation vector u (koff0, kon0 on log scale)."""
    return dict(
        koff0=np.exp(u[0]),
        dx_off=u[1],
        kon0=np.exp(u[2]),
        dx_on=u[3],
        lambda0=u[4],
        lambda1=u[5],
        lambda2=u[6],
    )


def cfdr_in_box(u):
    """Same support as the CFDR prior used for the Bayesian fits."""
    return (
        0.01 <= u[1] <= 2 and 0.01 <= u[3] <= 2 and u[4] >= 0 and u[5] >= 0 and 0.001 <= u[6] <= 1
    )


def two_stage_nm(f, u0, max_fev):
    """Nelder-Mead from u0, restarted from its optimum with tighter tolerances."""
    r = minimize(f, u0, method="Nelder-Mead", options=dict(maxfev=max_fev, xatol=1e-4, fatol=1e-4))
    r = minimize(f, r.x, method="Nelder-Mead", options=dict(maxfev=max_fev, xatol=1e-5, fatol=1e-5))
    return -r.fun, r.x.tolist()


def objective(loglik):
    """Negative log-likelihood with a flat penalty where the likelihood is not finite."""

    def f(u):
        v = loglik(u)
        return -v if np.isfinite(v) else PENALTY

    return f


def sr_start(rng):
    """Random SR start [log k11, log k10, a, log k12, f0]."""
    return np.array(
        [
            rng.uniform(-5, 1),
            rng.uniform(-6, 0),
            rng.uniform(0.1, 1.5),
            rng.uniform(-5, 1),
            rng.uniform(5, 100),
        ]
    )


def tstp_start(rng):
    """Random TSTP start. The first call draws 4 values and keeps one: kept as in the paper run
    so that the random stream (and hence the reported fits) is reproduced."""
    return np.r_[
        rng.uniform(-5, 0, 4)[[0]],
        rng.uniform(-1, 1),
        rng.uniform(-5, 0),
        rng.uniform(-1, 1),
        rng.uniform(-5, 0),
        rng.uniform(-1, 1),
        rng.uniform(-5, 0),
        rng.uniform(-1, 1),
        rng.uniform(0.1, 0.9),
    ]


# ---------------------------------------------------------------- lifetimes-only data


def load_lifetimes(tag):
    """Lifetime dataset `tag` prepared for the grid likelihoods; returns (S, n_lifetimes).
    Censored lifetimes (stored as nan/inf) are set to the protocol's maximum observation time."""
    proto = tag.split("_")[0]
    d = np.load(synthetic_dataset(tag))
    cond, life = d["cond_"], d["life_"]
    cens = ~np.isfinite(life)
    T = np.where(cens, [P.tmax(proto, P.CONDS[proto][c]) for c in cond], life)
    return L.prepare(proto, cond, T, cens), len(T)


def cfdr_lifetime_loglik_N(u, S):
    """Lifetimes-only CFDR log-likelihood for each N in lifetime_lik.NS (prior on N removed)."""
    return L.loglik(cfdr_params(u), S) - L.LPN


def cfdr_lifetime_loglik(u, S):
    """Lifetimes-only CFDR log-likelihood, profiled over N."""
    if not cfdr_in_box(u):
        return -np.inf
    return float(np.max(cfdr_lifetime_loglik_N(u, S)))


def fit_lifetimes(model, tag, seed, max_fev):
    """One start of the lifetimes-only fit of `model` ('cfdr', 'tstp' or 'sr') to dataset `tag`."""
    S, _ = load_lifetimes(tag)
    rng = np.random.default_rng(seed)
    if model == "cfdr":
        f, u0 = objective(lambda u: cfdr_lifetime_loglik(u, S)), P.prior_draw(rng)
    elif model == "tstp":
        f, u0 = objective(lambda u: TS.loglik(u, S)), tstp_start(rng)
    else:
        f, u0 = objective(lambda u: SR.loglik(u, S)), sr_start(rng)
    ll, x = two_stage_nm(f, u0, max_fev)
    return model, ll, x


def best_N_lifetimes(x, S):
    return int(L.NS[np.argmax(cfdr_lifetime_loglik_N(np.asarray(x), S))])


# ---------------------------------------------------------------- full n(t) data


def cfdr_nt_loglik(u, Dc):
    """Exact CFDR path log-likelihood of n(t) data, profiled over N in 2..10 (no prior on N)."""
    if not cfdr_in_box(u):
        return -np.inf
    p = cfdr_params(u)
    return float(np.max([ramp_loglik(Dc, p, int(N), P.KBT) for N in N_RANGE_NT]))


def best_N_nt(x, Dc):
    p = cfdr_params(np.asarray(x))
    return int(N_RANGE_NT[np.argmax([ramp_loglik(Dc, p, int(N), P.KBT) for N in N_RANGE_NT])])


def fit_nt(args):
    """One start of the n(t) fit: args = (model, seed, D, cond, Dc, proto, max_fev).
    D are the raw intervals (SR likelihood), Dc the intervals refined for the CFDR likelihood."""
    model, seed, D, cond, Dc, proto, max_fev = args
    rng = np.random.default_rng(seed)
    if model == "sr":
        f, u0 = objective(lambda u: NT.loglik(u, D, cond, proto)), sr_start(rng)
    else:
        f, u0 = objective(lambda u: cfdr_nt_loglik(u, Dc)), P.prior_draw(rng)
    ll, x = two_stage_nm(f, u0, max_fev)
    return model, ll, x


def run_nt_crossfit(D, cond, proto, n_starts, max_fev, pool):
    """SR and CFDR multi-start ML fits to the same n(t) data; returns (results, best N of CFDR).
    Start seeds 3000 + k for both models, as in the paper run."""
    Dc = P.refine(D, proto, cond)
    jobs = [
        (m, 3000 + k, D, cond, Dc, proto, max_fev) for m in ("sr", "cfdr") for k in range(n_starts)
    ]
    R = pool.map(fit_nt, jobs)
    out = summarise(R, ("sr", "cfdr"), n_obs=None)
    return out, best_N_nt(out["cfdr"]["x"], Dc)


# ---------------------------------------------------------------- summaries and output


def summarise(R, models, n_obs):
    """Best start per model from a list of (model, loglik, x); AIC (and BIC if n_obs is given)."""
    out = {}
    for m in models:
        kp = N_PARAMS[m]
        best = max((r for r in R if r[0] == m), key=lambda r: r[1])
        out[m] = dict(ll=best[1], k=kp, aic=2 * kp - 2 * best[1])
        if n_obs is not None:
            out[m]["bic"] = kp * np.log(n_obs) - 2 * best[1]
        out[m]["x"] = best[2]
        out[m]["starts"] = [float(round(r[1], 1)) for r in R if r[0] == m]
    return out


def csv_row(dataset, model, res, n_obs, extra=None):
    """One tidy row: fit statistics, named physical parameters and a summary of the starts."""
    kp, ll = res["k"], res["ll"]
    starts = np.array(res["starts"])
    row = dict(dataset=dataset, model=model, n_obs=n_obs, loglik=ll, k=kp, aic=2 * kp - 2 * ll)
    row["bic"] = kp * np.log(n_obs) - 2 * ll
    x = np.array(res["x"], float)
    for i, col in enumerate(PARAM_COLS[model]):
        row[col] = np.exp(x[i]) if i in LOG_COLS[model] else x[i]
    row.update(extra or {})
    row["n_starts"] = len(starts)
    row["n_starts_failed"] = int(np.sum(starts <= -PENALTY / 2))
    row["n_starts_within_1_of_best"] = int(np.sum(starts >= round(ll, 1) - 1))
    row["start_logliks"] = ";".join(f"{s:.1f}" for s in starts)
    return row


def nt_crossfit_cli(doc, script_file, make_data, header):
    """Command line shared by scripts 31 and 32: PROTO SEED [--n-starts] [--max-fev] [--n-procs]
    [--quick]. make_data(proto, seed) -> (D, cond); header(D, cond, proto, seed) -> str.
    Writes fit_<proto>_<seed>.json/.csv and fits.csv to results/<script stem>/."""
    import argparse
    from multiprocessing import Pool
    from pathlib import Path

    import pandas as pd

    from cfdr.paths import results_dir

    n_starts_def, max_fev_def, quick_starts, quick_fev = 8, 2500, 2, 300
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("proto", choices=sorted(P.CONDS))
    ap.add_argument("seed", type=int)
    ap.add_argument("--n-starts", type=int, default=None, help=f"starts per model ({n_starts_def})")
    ap.add_argument("--max-fev", type=int, default=None, help=f"maxfev per stage ({max_fev_def})")
    ap.add_argument("--n-procs", type=int, default=None, help="pool size (default 2 * n-starts)")
    ap.add_argument(
        "--quick", action="store_true", help=f"{quick_starts} starts, maxfev {quick_fev}"
    )
    a = ap.parse_args()
    n_starts = a.n_starts or (quick_starts if a.quick else n_starts_def)
    max_fev = a.max_fev or (quick_fev if a.quick else max_fev_def)
    out_dir = results_dir(Path(script_file).stem)

    D, cond = make_data(a.proto, a.seed)
    print(header(D, cond, a.proto, a.seed), flush=True)
    with Pool(a.n_procs or 2 * n_starts) as pool:
        out, N_best = run_nt_crossfit(D, cond, a.proto, n_starts, max_fev, pool)
    name = f"{a.proto}_{a.seed}"
    dump_json(out, out_dir / f"fit_{name}.json")
    n_traj, extra = len(np.unique(D["traj"])), {"n_intervals": len(D["n"])}
    rows = [
        csv_row(name, "sr", out["sr"], n_traj, extra),
        csv_row(name, "cfdr", out["cfdr"], n_traj, {**extra, "N": N_best}),
    ]
    pd.DataFrame(rows).to_csv(out_dir / f"fit_{name}.csv", index=False)
    files = sorted(out_dir.glob("fit_*.csv"))
    pd.concat([pd.read_csv(f) for f in files]).to_csv(out_dir / "fits.csv", index=False)
    s, c = out["sr"], out["cfdr"]
    print(
        f"  SR ll={s['ll']:.2f} AIC={s['aic']:.1f} | CFDR ll={c['ll']:.2f} AIC={c['aic']:.1f} | "
        f"dAIC(CFDR-SR)={c['aic'] - s['aic']:.1f}",
        flush=True,
    )


def dump_json(obj, path):
    with open(path, "w") as fh:
        json.dump(obj, fh)


def load_json(path):
    with open(path) as fh:
        return json.load(fh)
