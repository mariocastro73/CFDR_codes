"""Gillespie simulation of the CFDR chain at constant force.

Each trajectory starts at n0, runs until absorption (n = 0) or is right-censored
at t_max, and is stored as a list of intervals of constant n.
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

# Scalar copies of the rates in cfdr.rates: avoiding numpy array handling in the
# inner loop makes the simulation several times faster. The clipping (upper clip
# only on the death exponent, lower clip on the birth exponents) is part of the
# published datasets and must not be changed.


def _death(n, F, koff0, dx_off, kBT):
    if n <= 0:
        return 0.0
    arg = F * dx_off / (n * kBT)
    arg = min(arg, 500.0)
    return n * koff0 * np.exp(arg)


def _birth(n, F, N, kon0, dx_on, kBT, lambda0, lambda1, lambda2):
    if n <= 0 or n >= N:
        return 0.0
    sb = (N - n) * kon0 * np.exp(max(-F * dx_on / kBT, -500.0))
    lam = max((lambda0 + lambda1 * F) * np.exp(max(-lambda2 * F, -500.0)), 0.0)
    return sb + lam


def _interval(t_start, t_end, n_s, n_e, etype, F):
    return {
        "time_start": t_start,
        "time_end": t_end,
        "duration": t_end - t_start,
        "n_start": n_s,
        "n_end": n_e,
        "event_type": etype,
        "F_start": F,
        "F_end": F,
    }


def simulate_trajectory(force_value, n0, N, kBT, params, t_max, rng):
    """Run one Gillespie trajectory at constant force.

    Parameters
    ----------
    force_value : float, force in pN.
    n0 : int, initial number of contacts.
    N : int, maximum number of contacts.
    kBT : float, thermal energy in pN nm.
    params : dict with koff0, dx_off, kon0, dx_on, lambda0, lambda1, lambda2.
    t_max : float, censoring time in s.
    rng : numpy.random.Generator. Two draws per jump, in this order: the waiting
        time (exponential) and the jump direction (uniform).

    Returns
    -------
    intervals : list of dict (time_start, time_end, duration, n_start, n_end,
        event_type in {'death', 'birth', 'censored'}, F_start, F_end).
    absorbed : bool, False if censored at t_max.
    """
    n = int(n0)
    t = 0.0
    intervals = []

    koff0 = params["koff0"]
    dx_off = params["dx_off"]
    kon0 = params["kon0"]
    dx_on = params["dx_on"]
    l0 = params["lambda0"]
    l1 = params["lambda1"]
    l2 = params["lambda2"]
    F = float(force_value)

    while True:
        if n == 0:
            return intervals, True

        d = _death(n, F, koff0, dx_off, kBT)
        b = _birth(n, F, N, kon0, dx_on, kBT, l0, l1, l2)
        total = d + b

        if total == 0.0:
            intervals.append(_interval(t, t_max, n, n, "censored", F))
            return intervals, False

        dt = rng.exponential(1.0 / total)

        if t + dt > t_max:
            intervals.append(_interval(t, t_max, n, n, "censored", F))
            return intervals, False

        if rng.random() < d / total:
            n_new = n - 1
            etype = "death"
        else:
            n_new = n + 1
            etype = "birth"

        intervals.append(_interval(t, t + dt, n, n_new, etype, F))
        t += dt
        n = n_new


def simulate_force_grid(
    forces, n_replicates, n0, N, kBT, params, t_max, seed, regime, force_protocol="constant"
):
    """Simulate n_replicates trajectories at each constant force, one shared RNG.

    trajectory_id is unique over the grid: force_index * n_replicates + replicate.
    Every interval row also carries the trajectory lifetime (absorption time, or
    t_max if censored) and the absorbed flag.

    Returns
    -------
    pandas.DataFrame, one row per interval (the trajectory CSV format read by
    cfdr.likelihood and cfdr.protocols).
    """
    rng = np.random.default_rng(int(seed))
    rows = []

    for fi, F in enumerate(tqdm(forces, desc=f"Simulating {regime}", leave=False)):
        for rep in range(n_replicates):
            traj_id = fi * n_replicates + rep
            intervals, absorbed = simulate_trajectory(F, n0, N, kBT, params, t_max, rng)
            lifetime = intervals[-1]["time_end"] if intervals else t_max

            for iv in intervals:
                rows.append(
                    {
                        "regime": regime,
                        "trajectory_id": traj_id,
                        "force_protocol": force_protocol,
                        "force_value": float(F),
                        "replicate": rep,
                        "time_start": iv["time_start"],
                        "time_end": iv["time_end"],
                        "duration": iv["duration"],
                        "n_start": iv["n_start"],
                        "n_end": iv["n_end"],
                        "event_type": iv["event_type"],
                        "F_start": iv["F_start"],
                        "F_end": iv["F_end"],
                        "absorbed": absorbed,
                        "lifetime": lifetime,
                        "seed": int(seed),
                    }
                )

    return pd.DataFrame(rows)
