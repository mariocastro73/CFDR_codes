"""Exact path log-likelihood of the CFDR chain for interval-level trajectories.

For intervals of constant n and force F,

    log L = sum_intervals [ log(jump rate) - duration * (death rate + birth rate) ],

where the jump rate is the death rate for 'death' intervals, the birth rate for
'birth' intervals, and the jump term is absent for 'censored' intervals.
"""

import numpy as np


def path_log_likelihood(df, params, N, kBT):
    """Exact CTMC path log-likelihood of a trajectory DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame with columns n_start, F_start, duration, event_type
        (the format written by cfdr.simulate.simulate_force_grid).
    params : dict with koff0, dx_off, kon0, dx_on, lambda0, lambda1, lambda2.
    N : int, maximum number of contacts.
    kBT : float, pN nm.

    Returns
    -------
    float, or -inf if an observed jump has zero rate.
    """
    n = df["n_start"].values.astype(int)
    F = df["F_start"].values.astype(float)
    dur = df["duration"].values.astype(float)
    evt = df["event_type"].values

    koff0, dx_off = params["koff0"], params["dx_off"]
    kon0, dx_on = params["kon0"], params["dx_on"]
    l0, l1, l2 = params["lambda0"], params["lambda1"], params["lambda2"]

    dead_mask = n > 0
    safe_n = np.where(dead_mask, n, 1).astype(float)
    exp_d = np.where(dead_mask, np.clip(F * dx_off / (safe_n * kBT), -500.0, 500.0), 0.0)
    d_rate = np.where(dead_mask, n * koff0 * np.exp(exp_d), 0.0)

    # No birth from the absorbing state n = 0 or beyond the full state n = N.
    birth_ok = (n < N) & (n > 0)
    exp_b = np.clip(-F * dx_on / kBT, -500.0, 500.0)
    sb = np.where(birth_ok, (N - n) * kon0 * np.exp(exp_b), 0.0)
    lam = (l0 + l1 * F) * np.exp(np.clip(-l2 * F, -500.0, 500.0))
    lam = np.where(birth_ok, lam, 0.0)
    b_rate = sb + lam

    total = d_rate + b_rate
    ll = float(-np.sum(dur * total))

    d_jump = d_rate[evt == "death"]
    b_jump = b_rate[evt == "birth"]
    if len(d_jump) > 0 and np.any(d_jump <= 0):
        return -np.inf
    if len(b_jump) > 0 and np.any(b_jump <= 0):
        return -np.inf
    if len(d_jump) > 0:
        ll += float(np.sum(np.log(d_jump)))
    if len(b_jump) > 0:
        ll += float(np.sum(np.log(b_jump)))
    return ll
