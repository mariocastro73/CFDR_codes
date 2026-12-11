"""Bayesian fit of the CFDR model to synthetic constant-force trajectories (PyMC).

Exact CTMC path likelihood of the interval-level trajectories; the seven rate
parameters are sampled with NUTS and the number of contacts N (discrete,
Poisson(5) prior truncated to 1..10) with PyMC's categorical Gibbs step.
Priors and sampler settings come from configs/inference.yaml (seed 789,
4 chains x 2000 draws after 1000 tuning steps). This is the synthetic
parameter-recovery check of the paper (posterior vs true values).

The data are subsampled to --n-traj-per-force trajectories per force (default 10,
the value of the paper run; the original script default was 50).

Usage:
    uv run python scripts/03_fit_synthetic_hmc.py
    uv run python scripts/03_fit_synthetic_hmc.py \
        --data results/01_generate_synthetic_data/slip_trajectories.csv
    uv run python scripts/03_fit_synthetic_hmc.py --quick

Runtime: about 30 s for the default run (4 chains in parallel), a few seconds with --quick.

Outputs (results/03_fit_synthetic_hmc/<regime>/, regime read from the data):
    posterior_samples.csv     every draw: sample, chain, parameters (unit-suffixed
                              columns), N, log_likelihood
    posterior_summary.csv     parameter, unit, mean, sd, median, q025, q05, q50, q95, q975,
                              rhat, ess_bulk, true_value
    log_likelihood_trace.csv  sample, chain, log_likelihood
    run_metadata.csv          key, value (settings, run time, divergences)
"""

import argparse
import os
import time
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.stats import poisson as sp_poisson

from cfdr.io import load_config, save_csv
from cfdr.likelihood import path_log_likelihood
from cfdr.paths import DATA, ROOT, results_dir
from cfdr.rates import PARAM_COLUMNS

# Support of the discrete N prior.
N_VALS = np.arange(1, 11)
UNITS = {p: col[len(p) + 1 :] for p, col in PARAM_COLUMNS.items()}


def subsample_trajectories(df, n_per_force, seed):
    """Keep at most n_per_force randomly chosen trajectories at each force."""
    rng = np.random.default_rng(seed)
    parts = []
    for _, grp in df.groupby("force_value"):
        tids = grp["trajectory_id"].unique()
        if len(tids) > n_per_force:
            tids = rng.choice(tids, n_per_force, replace=False)
        parts.append(grp[grp["trajectory_id"].isin(tids)])
    return pd.concat(parts, ignore_index=True)


def extract_arrays(df):
    n_arr = df["n_start"].values.astype(np.float64)
    F_arr = df["F_start"].values.astype(np.float64)
    dur_arr = df["duration"].values.astype(np.float64)
    evt = df["event_type"].values
    evt_death = (evt == "death").astype(np.float64)
    evt_birth = (evt == "birth").astype(np.float64)
    return n_arr, F_arr, dur_arr, evt_death, evt_birth


def make_loglike_pt(n_arr, F_arr, dur_arr, evt_death, evt_birth, kBT):
    """PyTensor version of cfdr.likelihood.path_log_likelihood (data as constants)."""
    n_t = pt.as_tensor_variable(n_arr)
    F_t = pt.as_tensor_variable(F_arr)
    dur_t = pt.as_tensor_variable(dur_arr)
    ed_t = pt.as_tensor_variable(evt_death)
    eb_t = pt.as_tensor_variable(evt_birth)
    kBT_v = np.float64(kBT)
    EPS = np.float64(1e-300)

    def loglike(koff0, dx_off, kon0, dx_on, lambda0, lambda1, lambda2, N_int):
        N_f = pt.cast(N_int, "float64")

        dm = pt.gt(n_t, 0.0)
        safe_n = pt.where(dm, n_t, pt.ones_like(n_t))
        exp_d = pt.clip(F_t * dx_off / (safe_n * kBT_v), -500.0, 500.0)
        d_rate = pt.where(dm, n_t * koff0 * pt.exp(exp_d), pt.zeros_like(n_t))

        # No birth from n = 0 (absorbing) or n >= N.
        bm = pt.and_(pt.lt(n_t, N_f), pt.gt(n_t, 0.0))
        exp_b = pt.clip(-F_t * dx_on / kBT_v, -500.0, 500.0)
        sb = pt.where(bm, (N_f - n_t) * kon0 * pt.exp(exp_b), pt.zeros_like(n_t))
        lam_raw = (lambda0 + lambda1 * F_t) * pt.exp(pt.clip(-lambda2 * F_t, -500.0, 500.0))
        lam = pt.where(bm, pt.maximum(lam_raw, 0.0), pt.zeros_like(n_t))
        b_rate = sb + lam

        total = d_rate + b_rate
        ll = -pt.sum(dur_t * total)
        # EPS: a proposal with N below an observed n gives a zero birth rate; keep
        # the log finite so the Gibbs step for N can still move away from it.
        ll += pt.sum(ed_t * pt.log(pt.maximum(d_rate, EPS)))
        ll += pt.sum(eb_t * pt.log(pt.maximum(b_rate, EPS)))
        return ll

    return loglike


def build_model(n_arr, F_arr, dur_arr, evt_death, evt_birth, kBT, pcfg):
    loglike = make_loglike_pt(n_arr, F_arr, dur_arr, evt_death, evt_birth, kBT)

    probs_N = sp_poisson.pmf(N_VALS, mu=5)
    probs_N = probs_N / probs_N.sum()

    with pm.Model() as model:
        N_idx = pm.Categorical("N_idx", p=probs_N)
        N_int = pt.as_tensor(N_VALS)[N_idx]

        koff0 = pm.LogNormal("koff0", mu=pcfg["koff0"]["mu"], sigma=pcfg["koff0"]["sigma"])
        dx_off = pm.Uniform("dx_off", lower=pcfg["dx_off"]["lower"], upper=pcfg["dx_off"]["upper"])
        kon0 = pm.LogNormal("kon0", mu=pcfg["kon0"]["mu"], sigma=pcfg["kon0"]["sigma"])
        dx_on = pm.Uniform("dx_on", lower=pcfg["dx_on"]["lower"], upper=pcfg["dx_on"]["upper"])
        lambda0 = pm.HalfNormal("lambda0", sigma=pcfg["lambda0"]["sigma"])
        lambda1 = pm.HalfNormal("lambda1", sigma=pcfg["lambda1"]["sigma"])
        lambda2 = pm.Uniform(
            "lambda2", lower=pcfg["lambda2"]["lower"], upper=pcfg["lambda2"]["upper"]
        )

        pm.Potential("ll", loglike(koff0, dx_off, kon0, dx_on, lambda0, lambda1, lambda2, N_int))

    return model


def idata_to_samples_df(idata):
    """One row per draw (chain-major order), parameters named as in PARAM_COLUMNS."""
    post = idata.posterior
    n_chains, n_draws = post["koff0"].shape
    out = {
        "sample": np.tile(np.arange(n_draws), n_chains),
        "chain": np.repeat(np.arange(n_chains), n_draws),
    }
    for p, col in PARAM_COLUMNS.items():
        if p == "N":
            out[col] = N_VALS[post["N_idx"].values.astype(int).ravel()]
        else:
            out[col] = post[p].values.astype(float).ravel()
    return pd.DataFrame(out)


def compute_posterior_ll(samples_df, df_data, kBT):
    """Numpy path log-likelihood of the (subsampled) data at every draw."""
    ll_vals = []
    for _, row in samples_df.iterrows():
        params = {p: row[col] for p, col in PARAM_COLUMNS.items() if p != "N"}
        ll_vals.append(path_log_likelihood(df_data, params, int(row["N"]), kBT))
    return ll_vals


def make_posterior_summary(samples_df, idata, true_params):
    rhat = az.rhat(idata)
    ess = az.ess(idata, method="bulk")
    rows = []
    for p, col in PARAM_COLUMNS.items():
        vals = samples_df[col].values.astype(float)
        var = "N_idx" if p == "N" else p
        rows.append(
            {
                "parameter": p,
                "unit": UNITS[p],
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals)),
                "median": float(np.median(vals)),
                "q025": float(np.percentile(vals, 2.5)),
                "q05": float(np.percentile(vals, 5.0)),
                "q50": float(np.percentile(vals, 50.0)),
                "q95": float(np.percentile(vals, 95.0)),
                "q975": float(np.percentile(vals, 97.5)),
                "rhat": float(rhat[var]),
                "ess_bulk": float(ess[var]),
                "true_value": float(true_params.get(p, float("nan"))),
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default=DATA / "synthetic" / "catch_trajectories.csv")
    parser.add_argument("--config", default=ROOT / "configs" / "inference.yaml")
    parser.add_argument(
        "--true-params",
        default=None,
        help="YAML with the true parameters (default: <data stem>_params_used.yaml if present).",
    )
    parser.add_argument(
        "--n-traj-per-force",
        type=int,
        default=10,
        help="Trajectories kept per force (default 10 as in the paper run; <= 0 keeps all).",
    )
    parser.add_argument("--quick", action="store_true", help="2 chains x 100 draws, 100 tune.")
    parser.add_argument(
        "--outdir", default=None, help="Default results/03_fit_synthetic_hmc/<regime>."
    )
    args = parser.parse_args()

    inf_cfg = load_config(args.config)
    seed = int(inf_cfg.get("seed", 789))
    n_samples = int(inf_cfg.get("n_samples", 2000))
    n_chains = int(inf_cfg.get("n_chains", 4))
    tune = int(inf_cfg.get("tune", 1000))
    if args.quick:
        n_samples, n_chains, tune = 100, 2, 100
    kBT = float(inf_cfg.get("fixed", {}).get("kBT", 4.114))
    priors = inf_cfg["priors"]

    data = Path(args.data)
    true_path = Path(args.true_params) if args.true_params else None
    if true_path is None:
        true_path = data.with_name(data.stem + "_params_used.yaml")
    true_params = {"N": 5.0}
    if true_path.exists():
        true_params.update(
            {k: float(v) for k, v in load_config(true_path).get("params", {}).items()}
        )

    df = pd.read_csv(data)
    regime = str(df["regime"].iloc[0])
    outdir = Path(args.outdir) if args.outdir else results_dir(Path(__file__).stem) / regime
    if args.n_traj_per_force and args.n_traj_per_force > 0:
        df = subsample_trajectories(df, args.n_traj_per_force, seed)
    print(f"[data] {data}: {len(df)} intervals, {df['trajectory_id'].nunique()} trajectories")

    t0 = time.time()
    model = build_model(*extract_arrays(df), kBT, priors)
    with model:
        # progressbar=False: PyMC 6's rich progress bar imports matplotlib.
        idata = pm.sample(
            draws=n_samples,
            tune=tune,
            chains=n_chains,
            random_seed=seed,
            progressbar=False,
            return_inferencedata=True,
        )
    elapsed = time.time() - t0
    print(f"[sampling] done in {elapsed:.0f} s")

    samples_df = idata_to_samples_df(idata)
    samples_df["log_likelihood"] = compute_posterior_ll(samples_df, df, kBT)
    save_csv(samples_df, outdir / "posterior_samples.csv")
    save_csv(samples_df[["sample", "chain", "log_likelihood"]], outdir / "log_likelihood_trace.csv")

    summary_df = make_posterior_summary(samples_df, idata, true_params)
    save_csv(summary_df, outdir / "posterior_summary.csv")

    divergences = int(idata.sample_stats.diverging.values.sum())
    meta = {
        "data": os.path.relpath(data, ROOT),
        "config": os.path.relpath(args.config, ROOT),
        "regime": regime,
        "seed": seed,
        "n_samples": n_samples,
        "tune": tune,
        "n_chains": n_chains,
        "n_traj_per_force": args.n_traj_per_force,
        "n_intervals": len(df),
        "run_time_s": round(elapsed, 1),
        "divergences": divergences,
        "pymc_version": pm.__version__,
    }
    save_csv(
        pd.DataFrame({"key": list(meta), "value": list(meta.values())}), outdir / "run_metadata.csv"
    )

    cols = ["parameter", "mean", "sd", "q025", "q975", "rhat", "true_value"]
    print(summary_df[cols].to_string(index=False))
    print(f"divergences: {divergences}\n[output] {outdir}/")


if __name__ == "__main__":
    main()
