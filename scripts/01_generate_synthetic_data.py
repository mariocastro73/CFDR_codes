"""Generate the constant-force synthetic CFDR datasets (catch and slip regimes).

Gillespie trajectories of the CFDR chain at the forces listed in each YAML
config (configs/catch.yaml, configs/slip.yaml; seed, N, n0, t_max, replicates
and rate parameters in the config). With the default settings the catch output
is identical to data/synthetic/catch_trajectories.csv, the dataset of the
synthetic HMC validation in the paper (script 03).

--grid-search (catch regime only) first scans a 4 x 4 grid of lambda1, lambda2
and replaces the config values by the pair with the most pronounced catch peak
at 5-20 pN. The paper dataset was generated without it.

Usage:
    uv run python scripts/01_generate_synthetic_data.py
    uv run python scripts/01_generate_synthetic_data.py --config configs/catch.yaml --grid-search

Runtime: a few seconds.

Outputs (results/01_generate_synthetic_data/, one set per regime):
    <regime>_trajectories.csv               interval-level trajectories (one row per
                                            constant-n interval; input of script 03)
    <regime>_lifetime_summary.csv           Kaplan-Meier lifetime summary per force
    <regime>_trajectories_params_used.yaml  parameters actually simulated (true values)
"""

import argparse
from pathlib import Path

import yaml

from cfdr.io import load_config, save_csv
from cfdr.paths import ROOT, results_dir
from cfdr.simulate import simulate_force_grid
from cfdr.utils import compute_lifetime_summary, grid_search_catch_params

DEFAULT_CONFIGS = [ROOT / "configs" / "catch.yaml", ROOT / "configs" / "slip.yaml"]


def generate(config, out=None, summary_out=None, grid_search=False):
    """Simulate one config and write trajectories, lifetime summary and parameters."""
    cfg = load_config(config)
    regime = cfg["regime"]
    seed = cfg.get("seed", 0)
    N = cfg["N"]
    n0 = cfg.get("n0", N)
    kBT = cfg["kBT"]
    forces = list(cfg["forces"])
    n_rep = cfg["n_replicates"]
    t_max = cfg["t_max"]
    params = dict(cfg["params"])
    params["n0"] = n0

    if regime == "catch" and grid_search:
        print("[grid search] lambda1 x lambda2 for a catch peak in [5, 20] pN")
        l1, l2, score = grid_search_catch_params(params, N, kBT, forces, t_max, seed)
        print(f"[grid search] best lambda1={l1:.4f}, lambda2={l2:.4f}, peak/trough={score:.2f}")
        if score > 1.0:
            params["lambda1"] = l1
            params["lambda2"] = l2
        else:
            print("[grid search] no clear catch peak; keeping the config values")

    print(f"[simulate] regime={regime}, n_replicates={n_rep}, forces={forces}")
    df = simulate_force_grid(forces, n_rep, n0, N, kBT, params, t_max, seed, regime)
    print(f"[simulate] {len(df)} intervals, {df['trajectory_id'].nunique()} trajectories")

    outdir = results_dir(Path(__file__).stem)
    out = Path(out) if out else outdir / f"{regime}_trajectories.csv"
    summary_out = Path(summary_out) if summary_out else outdir / f"{regime}_lifetime_summary.csv"
    save_csv(df, out)

    summary = compute_lifetime_summary(df, regime, t_max)
    save_csv(summary, summary_out)

    # True parameter values, read by script 03 (--true-params).
    params_used = out.with_name(out.stem + "_params_used.yaml")
    record = {
        "regime": regime,
        "N": N,
        "n0": n0,
        "kBT": kBT,
        "t_max": t_max,
        "params": {k: float(v) for k, v in params.items() if k != "n0"},
    }
    with open(params_used, "w") as f:
        yaml.dump(record, f, default_flow_style=False)

    print(f"[output] {out}\n[output] {summary_out}\n[output] {params_used}")
    print("force_pN  absorbed  mean_lifetime_s")
    for _, row in summary.iterrows():
        print(
            f"{row['force_pN']:8.1f}  {row['n_absorbed']:3d}/{row['n_trajectories']:3d}"
            f"  {row['mean_lifetime_s']:.2f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--config",
        nargs="+",
        default=DEFAULT_CONFIGS,
        help="YAML config(s) (default: catch and slip).",
    )
    parser.add_argument("--out", default=None, help="Trajectory CSV path (single config only).")
    parser.add_argument(
        "--summary-out", default=None, help="Lifetime summary CSV path (single config only)."
    )
    parser.add_argument(
        "--grid-search",
        action="store_true",
        help="Catch regime: tune lambda1, lambda2 by a grid search before simulating.",
    )
    args = parser.parse_args()

    if len(args.config) > 1 and (args.out or args.summary_out):
        parser.error("--out/--summary-out need a single --config")
    for config in args.config:
        generate(config, args.out, args.summary_out, args.grid_search)


if __name__ == "__main__":
    main()
