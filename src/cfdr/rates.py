"""Transition rates of the CFDR birth-death chain.

State n in {0, ..., N} is the number of closed contacts; n = 0 is absorbing.
Force F in pN, distances in nm, kBT in pN nm, rates in 1/s.

All functions accept a scalar n and a scalar or array F.
"""

import numpy as np

# CSV column name (name + unit suffix) of each model parameter.
PARAM_COLUMNS = {
    "koff0": "koff0_per_s",
    "dx_off": "dx_off_nm",
    "kon0": "kon0_per_s",
    "dx_on": "dx_on_nm",
    "lambda0": "lambda0_per_s",
    "lambda1": "lambda1_per_s_per_pN",
    "lambda2": "lambda2_per_pN",
    "N": "N",
}

# Exponent clip: keeps exp() finite for extreme parameter proposals (MCMC, scans).
_CLIP = 500.0


def lambda_immigration(F, lambda0, lambda1, lambda2):
    """Force-induced recruitment rate lambda(F) = (lambda0 + lambda1 F) exp(-lambda2 F).

    Clamped at 0 so that negative parameter proposals never give a negative rate.
    """
    F = np.asarray(F, dtype=float)
    val = (lambda0 + lambda1 * F) * np.exp(np.clip(-lambda2 * F, -_CLIP, _CLIP))
    return np.maximum(val, 0.0)


def _zero_like(F):
    F_arr = np.asarray(F, dtype=float)
    return np.zeros_like(F_arr) if F_arr.ndim > 0 else 0.0


def death_rate(n, F, N, koff0, dx_off, kBT):
    """Rupture rate n koff0 exp(F dx_off / (n kBT)); 0 for n <= 0.

    N is unused but kept so that death_rate and birth_rate share a call signature.
    """
    if n <= 0:
        return _zero_like(F)
    F = np.asarray(F, dtype=float)
    exponent = np.clip(F * dx_off / (n * kBT), -_CLIP, _CLIP)
    return n * koff0 * np.exp(exponent)


def standard_birth_rate(n, F, N, kon0, dx_on, kBT):
    """Rebinding rate (N - n) kon0 exp(-F dx_on / kBT); 0 for n >= N."""
    if n >= N:
        return _zero_like(F)
    F = np.asarray(F, dtype=float)
    exponent = np.clip(-F * dx_on / kBT, -_CLIP, _CLIP)
    return (N - n) * kon0 * np.exp(exponent)


def birth_rate(n, F, N, kon0, dx_on, kBT, lambda0, lambda1, lambda2):
    """Total birth rate: rebinding plus recruitment lambda(F).

    0 at the absorbing state n = 0 and at the full state n = N.
    """
    if n <= 0 or n >= N:
        return _zero_like(F)
    sb = standard_birth_rate(n, F, N, kon0, dx_on, kBT)
    lam = lambda_immigration(F, lambda0, lambda1, lambda2)
    return sb + lam


def total_exit_rate(n, F, N, params, kBT):
    """Total rate out of state n; params holds koff0, dx_off, kon0, dx_on, lambda0-2."""
    d = death_rate(n, F, N, params["koff0"], params["dx_off"], kBT)
    b = birth_rate(
        n,
        F,
        N,
        params["kon0"],
        params["dx_on"],
        kBT,
        params["lambda0"],
        params["lambda1"],
        params["lambda2"],
    )
    return d + b
