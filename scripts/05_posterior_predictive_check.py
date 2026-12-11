"""Posterior predictive check of the synthetic HMC fit (force-lifetime curve).

Draws --n-ppc posterior samples from the output of script 03, simulates
--n-rep trajectories per force for each draw (forces, t_max, seed from the
regime config), and compares the Kaplan-Meier mean lifetime of the observed
dataset with the 90% posterior predictive band at each force.

Usage:
    uv run python scripts/05_posterior_predictive_check.py
    uv run python scripts/05_posterior_predictive_check.py --regime slip \
        --observed results/01_generate_synthetic_data/slip_trajectories.csv

Runtime: about 10 s with the defaults.

Outputs (results/05_posterior_predictive_check/<regime>/):
    observed_lifetime_summary.csv  KM lifetime summary of the observed data per force
    ppc_lifetime_summary.csv       posterior_sample, force_pN, mean/median/q05/q95 lifetime_s
                                   of each simulated draw
    ppc_diagnostics.csv            force_pN, observed mean, PPC mean and 90% band,
                                   observed_inside_90pct_band
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from cfdr.io import load_config, save_csv
from cfdr.paths import DATA, RESULTS, ROOT, results_dir
from cfdr.posterior_predictive import ppc_diagnostics, ppc_simulate_sample
from cfdr.utils import compute_lifetime_summary


def thin_posterior(samples_df, n_ppc, seed):
    """n_ppc draws chosen at random without replacement, kept in file order."""
    rng = np.random.default_rng(seed)
    all_idx = np.arange(len(samples_df))
    selected = rng.choice(all_idx, size=min(n_ppc, len(all_idx)), replace=False)
    return samples_df.iloc[sorted(selected)].reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--regime", default="catch", help="Selects the default paths below.")
    parser.add_argument(
        "--observed", default=None, help="Default data/synthetic/<regime>_trajectories.csv."
    )
    parser.add_argument(
        "--samples",
        default=None,
        help="Default results/03_fit_synthetic_hmc/<regime>/posterior_samples.csv.",
    )
    parser.add_argument("--config", default=None, help="Default configs/<regime>.yaml.")
    parser.add_argument(
        "--outdir", default=None, help="Default results/05_posterior_predictive_check/<regime>."
    )
    parser.add_argument("--n-ppc", type=int, default=50, help="Posterior draws (default 50).")
    parser.add_argument(
        "--n-rep", type=int, default=20, help="Trajectories per force and draw (default 20)."
    )
    args = parser.parse_args()

    r = args.regime
    observed = args.observed or DATA / "synthetic" / f"{r}_trajectories.csv"
    samples = args.samples or RESULTS / "03_fit_synthetic_hmc" / r / "posterior_samples.csv"
    config = args.config or ROOT / "configs" / f"{r}.yaml"
    outdir = Path(args.outdir) if args.outdir else results_dir(Path(__file__).stem) / r

    cfg = load_config(config)
    forces = list(cfg["forces"])
    t_max = float(cfg["t_max"])
    N = int(cfg["N"])
    kBT = float(cfg["kBT"])
    seed = int(cfg.get("seed", 0))

    obs_summary = compute_lifetime_summary(pd.read_csv(observed), cfg["regime"], t_max)
    ppc_samples = thin_posterior(pd.read_csv(samples), args.n_ppc, seed)
    print(f"[ppc] {len(ppc_samples)} draws x {args.n_rep} reps x {len(forces)} forces")

    ppc_summaries = []
    for i, (_, row) in enumerate(tqdm(ppc_samples.iterrows(), total=len(ppc_samples))):
        try:
            ppc_summaries.append(
                ppc_simulate_sample(row, forces, args.n_rep, N, kBT, t_max, seed, i)
            )
        except Exception as e:  # one bad draw should not discard the whole check
            print(f"[warn] PPC draw {i} failed: {e}")
    if not ppc_summaries:
        raise SystemExit("no PPC draw completed")

    save_csv(obs_summary, outdir / "observed_lifetime_summary.csv")
    cols = ["posterior_sample", "force_pN", "mean_lifetime_s", "median_lifetime_s"]
    cols += ["q05_lifetime_s", "q95_lifetime_s"]
    save_csv(pd.concat(ppc_summaries, ignore_index=True)[cols], outdir / "ppc_lifetime_summary.csv")
    diag_df = ppc_diagnostics(obs_summary, ppc_summaries)
    save_csv(diag_df, outdir / "ppc_diagnostics.csv")

    n_inside = diag_df["observed_inside_90pct_band"].sum()
    print(f"observed inside 90% PPC band: {n_inside}/{len(diag_df)} forces")
    cols = ["force_pN", "observed_mean_lifetime_s", "ppc_mean_lifetime_mean_s"]
    print(diag_df[cols + ["observed_inside_90pct_band"]].to_string(index=False))
    print(f"[output] {outdir}/")


if __name__ == "__main__":
    main()
