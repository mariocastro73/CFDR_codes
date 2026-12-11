"""Two-state two-pathway (TSTP) model (Evans 2004; SM Sec. S2.2): lifetimes-only likelihood.

Two bound states C1, C2 interconvert (k12: C1 -> C2, k21: C2 -> C1) and each dissociates
(k10 from C1, k20 from C2). All rates follow Bell's law k(F) = k(0) exp(x F / kBT).
Parameter vector th = [log k10, x10, log k20, x20, log k12, x12, log k21, x21, w]: rates in 1/s
at F = 0, distances x in nm, w = P(C1 at t = 0). The death flux is k10 P1 + k20 P2.
The signs of the x are not constrained, so catch behaviour is allowed.
The likelihood uses the same grid machinery as cfdr.lifetime_lik.
"""

import numpy as np
from scipy.linalg import expm

from cfdr.lifetime_lik import KBT, G

LO = np.array([-12, -3, -12, -3, -12, -3, -12, -3, 0.0])
HI = np.array([4, 3, 4, 3, 4, 3, 4, 3, 1.0])


def rates(F, th):
    """Rates (k10, k20, k12, k21) at force F; exponents clipped to avoid overflow."""
    F = np.asarray(F, float)

    def bell(i_log_k0, i_x):
        return np.exp(np.clip(th[i_log_k0] + th[i_x] * F / KBT, -50, 50))

    return bell(0, 1), bell(2, 3), bell(4, 5), bell(6, 7)


def gen(F, th):
    """Transient generator M[..., to, from] over (C1, C2); F scalar or array."""
    k10, k20, k12, k21 = rates(F, th)
    M = np.zeros(F.shape + (2, 2) if hasattr(F, "shape") else (2, 2))
    M[..., 0, 0] = -(k12 + k10)
    M[..., 0, 1] = k21
    M[..., 1, 0] = k12
    M[..., 1, 1] = -(k21 + k20)
    return M


def loglik(th, S):
    """Log-likelihood of the lifetimes in S (from lifetime_lik.prepare); -inf outside [LO, HI]."""
    if np.any(th < LO) or np.any(th > HI):
        return -np.inf
    P_ = np.zeros((S["C"], G + 1, 2))
    P_[:, 0] = [th[8], 1 - th[8]]
    if S["h"].max() > 0:
        step = expm(gen(S["Fmid"], th) * S["h"][:, None, None, None])
        for s in range(G):
            P_[:, s + 1] = np.einsum("cij,cj->ci", step[:, s], P_[:, s])
    else:
        P_[:] = P_[:, :1]
    ps = P_[S["cond"], S["g"]]
    pT = np.einsum("tij,tj->ti", expm(gen(S["Fp"], th) * S["ln"][:, None, None]), ps)
    k10, k20, _, _ = rates(S["FT"], th)
    v = np.where(S["cens"], pT.sum(1), k10 * pT[:, 0] + k20 * pT[:, 1])
    return float(np.sum(np.log(np.maximum(v, 1e-300)))) if np.all(v > 0) else -np.inf
