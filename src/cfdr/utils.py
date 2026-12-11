"""Kaplan-Meier lifetime summaries and the catch-regime parameter search."""

import numpy as np
import pandas as pd
from tqdm import tqdm

from .simulate import simulate_force_grid


def km_survival_curve(event_times, absorbed):
    """Kaplan-Meier survival curve.

    Parameters
    ----------
    event_times : array of float, absorption time or censoring time (t_max).
    absorbed : array of bool, True for absorption, False for censoring.

    Returns
    -------
    times, survival : arrays; times starts at 0 with S = 1 and then lists the
        distinct absorption times with S(t) just after each of them.
    """
    event_times = np.asarray(event_times, dtype=float)
    absorbed = np.asarray(absorbed, dtype=bool)

    order = np.argsort(event_times)
    t_sorted = event_times[order]
    evt_sorted = absorbed[order]

    n = len(t_sorted)
    at_risk = n
    S = 1.0
    times = [0.0]
    surv = [1.0]

    i = 0
    while i < n:
        ti = t_sorted[i]
        d = 0  # absorptions at ti
        skip = 0  # all observations (absorbed or censored) at ti
        j = i
        while j < n and t_sorted[j] == ti:
            if evt_sorted[j]:
                d += 1
            skip += 1
            j += 1
        if d > 0:
            S = S * (1.0 - d / at_risk)
            times.append(ti)
            surv.append(S)
        at_risk -= skip
        i = j

    return np.array(times), np.array(surv)


def km_restricted_mean(event_times, absorbed, t_max):
    """Restricted mean lifetime: integral of the KM curve from 0 to t_max.

    A left Riemann sum is exact for the right-continuous step function; the
    trapezoid rule would cut the corners of every step.
    """
    event_times = np.asarray(event_times, dtype=float)
    absorbed = np.asarray(absorbed, dtype=bool)
    if len(event_times) == 0:
        return np.nan

    times, surv = km_survival_curve(event_times, absorbed)

    # Hold the last value up to t_max.
    mask = times <= t_max
    t_ext = np.append(times[mask], t_max)
    s_ext = np.append(surv[mask], surv[mask][-1] if mask.any() else 1.0)
    return float(np.sum(s_ext[:-1] * np.diff(t_ext)))


def km_quantile(event_times, absorbed, q):
    """Smallest t with KM S(t) <= 1 - q; nan if the curve never gets there."""
    event_times = np.asarray(event_times, dtype=float)
    absorbed = np.asarray(absorbed, dtype=bool)

    times, surv = km_survival_curve(event_times, absorbed)
    threshold = 1.0 - q
    idx = np.searchsorted(-surv, -threshold)  # first S <= threshold
    if idx >= len(surv):
        return np.nan
    return float(times[idx])


def compute_lifetime_summary(df, regime, t_max):
    """Per-force lifetime summary of an interval-level trajectory DataFrame.

    Mean, median and quantiles come from the Kaplan-Meier curve (censoring at
    t_max); std and sem use the absorbed trajectories only.

    Returns
    -------
    pandas.DataFrame with columns regime, force_pN, n_trajectories, n_absorbed,
    n_censored, mean_lifetime_s, median_lifetime_s, std_lifetime_s,
    sem_lifetime_s, q05_lifetime_s, q95_lifetime_s (one row per force).
    """
    # lifetime and absorbed are repeated on every interval row of a trajectory.
    traj_df = (
        df.groupby("trajectory_id")
        .agg(
            force_value=("force_value", "first"),
            lifetime=("lifetime", "first"),
            absorbed=("absorbed", "first"),
        )
        .reset_index()
    )

    rows = []
    for fval, grp in traj_df.groupby("force_value"):
        lts = grp["lifetime"].values.astype(float)
        abs_ = grp["absorbed"].values.astype(bool)
        n_traj = len(grp)
        n_abs = int(abs_.sum())

        abs_lts = lts[abs_]
        std_lt = float(abs_lts.std()) if len(abs_lts) > 1 else np.nan
        sem_lt = float(abs_lts.std() / np.sqrt(len(abs_lts))) if len(abs_lts) > 1 else np.nan

        rows.append(
            {
                "regime": regime,
                "force_pN": float(fval),
                "n_trajectories": n_traj,
                "n_absorbed": n_abs,
                "n_censored": n_traj - n_abs,
                "mean_lifetime_s": km_restricted_mean(lts, abs_, t_max),
                "median_lifetime_s": km_quantile(lts, abs_, 0.5),
                "std_lifetime_s": std_lt,
                "sem_lifetime_s": sem_lt,
                "q05_lifetime_s": km_quantile(lts, abs_, 0.05),
                "q95_lifetime_s": km_quantile(lts, abs_, 0.95),
            }
        )

    return pd.DataFrame(rows).sort_values("force_pN").reset_index(drop=True)


def _evaluate_catch_score(summary):
    """Peak/trough ratio of the mean lifetime, or -inf if not a usable catch curve.

    Usable means: interior peak at 5-20 pN with at least 50% of the trajectories
    absorbed at the peak force (otherwise the mean is dominated by censoring).
    """
    if summary is None or len(summary) < 3:
        return -np.inf

    fvals = summary["force_pN"].values
    mean_lt = summary["mean_lifetime_s"].values
    if np.all(np.isnan(mean_lt)):
        return -np.inf

    peak_idx = int(np.nanargmax(mean_lt))
    peak_force = float(fvals[peak_idx])
    peak_lt = float(mean_lt[peak_idx])

    if peak_idx == 0 or peak_idx == len(fvals) - 1:
        return -np.inf
    if not (5.0 <= peak_force <= 20.0):
        return -np.inf

    row = summary[summary["force_pN"] == peak_force]
    if len(row) > 0:
        abs_frac = row["n_absorbed"].values[0] / max(row["n_trajectories"].values[0], 1)
        if abs_frac < 0.5:
            return -np.inf

    trough_lt = float(np.nanmin(mean_lt))
    if trough_lt <= 0:
        return -np.inf
    return peak_lt / trough_lt


def grid_search_catch_params(base_params, N, kBT, forces, t_max, seed):
    """Pick lambda1, lambda2 that give the clearest catch peak at 5-20 pN.

    4 x 4 log-spaced grid (lambda1 in [0.05, 0.5] 1/(s pN), lambda2 in
    [0.02, 0.2] 1/pN), 30 replicates per force, the same seed (seed + 10000) at
    every grid point so that scores are compared with common random numbers.

    Returns
    -------
    (lambda1, lambda2, score); the base values and -inf if no grid point scores.
    """
    l1_grid = np.logspace(np.log10(0.05), np.log10(0.5), 4)
    l2_grid = np.logspace(np.log10(0.02), np.log10(0.2), 4)

    best_l1 = base_params["lambda1"]
    best_l2 = base_params["lambda2"]
    best_score = -np.inf
    n_search = 30

    grid = [(l1, l2) for l1 in l1_grid for l2 in l2_grid]
    for l1, l2 in tqdm(grid, desc="Grid search (lambda1, lambda2)"):
        params = {**base_params, "lambda1": l1, "lambda2": l2}
        df = simulate_force_grid(
            forces,
            n_search,
            int(base_params.get("n0", N)),
            N,
            kBT,
            params,
            t_max,
            seed + 10000,
            "catch_search",
        )
        score = _evaluate_catch_score(compute_lifetime_summary(df, "catch_search", t_max))
        if score > best_score:
            best_score = score
            best_l1 = float(l1)
            best_l2 = float(l2)

    return best_l1, best_l2, float(best_score)
