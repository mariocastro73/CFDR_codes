"""Posterior predictive checks of the force-lifetime curve."""

import pandas as pd

from .rates import PARAM_COLUMNS
from .simulate import simulate_force_grid
from .utils import compute_lifetime_summary


def ppc_simulate_sample(sample_row, forces, n_rep, N, kBT, t_max, seed, sample_idx):
    """Simulate the force-lifetime summary for one posterior draw.

    Parameters
    ----------
    sample_row : pandas.Series, one row of posterior_samples.csv (columns named
        as in cfdr.rates.PARAM_COLUMNS).
    forces : list of float, pN.
    n_rep : int, trajectories per force.
    N : int, used only if the draw has no N column.
    kBT : float, pN nm.
    t_max : float, censoring time in s.
    seed, sample_idx : the simulation uses seed + sample_idx, so every draw has
        its own reproducible stream.

    Returns
    -------
    pandas.DataFrame from compute_lifetime_summary plus a posterior_sample column.
    Trajectories start from the full state n0 = N of the draw.
    """
    params = {p: float(sample_row[col]) for p, col in PARAM_COLUMNS.items() if p != "N"}
    N_use = int(sample_row["N"]) if "N" in sample_row.index else N

    df = simulate_force_grid(
        forces, n_rep, N_use, N_use, kBT, params, t_max, seed + sample_idx, "ppc"
    )
    summary = compute_lifetime_summary(df, "ppc", t_max)
    summary["posterior_sample"] = sample_idx
    return summary


def ppc_diagnostics(observed_summary, ppc_summaries):
    """Compare the observed KM mean lifetime with its posterior predictive band.

    Parameters
    ----------
    observed_summary : DataFrame from compute_lifetime_summary of the data.
    ppc_summaries : list of DataFrames from ppc_simulate_sample.

    Returns
    -------
    pandas.DataFrame, one row per force: force_pN, observed_mean_lifetime_s,
    ppc_mean_lifetime_mean_s, ppc_mean_lifetime_q05_s, ppc_mean_lifetime_q95_s,
    observed_inside_90pct_band.
    """
    ppc_all = pd.concat(ppc_summaries, ignore_index=True)

    rows = []
    for fval, obs_row in observed_summary.set_index("force_pN").iterrows():
        sub = ppc_all[ppc_all["force_pN"] == fval]["mean_lifetime_s"]
        if len(sub) == 0:
            continue
        ppc_q05 = float(sub.quantile(0.05))
        ppc_q95 = float(sub.quantile(0.95))
        obs_mean = float(obs_row["mean_lifetime_s"])
        rows.append(
            {
                "force_pN": fval,
                "observed_mean_lifetime_s": obs_mean,
                "ppc_mean_lifetime_mean_s": float(sub.mean()),
                "ppc_mean_lifetime_q05_s": ppc_q05,
                "ppc_mean_lifetime_q95_s": ppc_q95,
                "observed_inside_90pct_band": ppc_q05 <= obs_mean <= ppc_q95,
            }
        )

    return pd.DataFrame(rows).sort_values("force_pN").reset_index(drop=True)
