"""Exact mean lifetime of the CFDR chain from its transient sub-generator.

The chain lives on n = 1..N bound contacts (n = 0 is absorbing). Restricted to the
transient states, the generator A is tridiagonal (index i = n - 1):

    A[i, i]     = -(death_n + birth_n)
    A[i, i - 1] = death_n         (n -> n - 1)
    A[i, i + 1] = birth_n         (n -> n + 1, zero for n = N)

and the vector of mean first-passage times to n = 0 solves (-A) tau = 1, so
tau[n0 - 1] is the mean lifetime of a bond that starts with n0 contacts.
The same matrix and solve are used by the scripts that need exact mean lifetimes
(no simulation, no Kramers/Bell approximation).
"""

import numpy as np

from cfdr.rates import birth_rate, death_rate

KBT = 4.114  # pN nm


def tridiagonal_generator(death, birth):
    """Assemble the transient sub-generator from per-state rates.

    death, birth: sequences of length N with the rates of states n = 1..N (scalars,
    or arrays of a common shape S for a grid of forces). birth[N - 1] must be zero.
    Returns an array of shape S + (N, N).
    """
    N = len(death)
    A = np.zeros(np.broadcast(*death, *birth).shape + (N, N))
    for i in range(N):
        A[..., i, i] = -(death[i] + birth[i])
        if i > 0:
            A[..., i, i - 1] = death[i]
        if i < N - 1:
            A[..., i, i + 1] = birth[i]
    return A


def cfdr_generator(F, N, koff0, dx_off, kon0, dx_on, lambda0, lambda1, lambda2, kBT=KBT):
    """Transient sub-generator of the CFDR chain at force F (scalar or 1-D array, pN).

    Shape (N, N) for scalar F, (len(F), N, N) for an array.
    """
    death = [death_rate(n, F, N, koff0, dx_off, kBT) for n in range(1, N + 1)]
    birth = [
        birth_rate(n, F, N, kon0, dx_on, kBT, lambda0, lambda1, lambda2) for n in range(1, N + 1)
    ]
    return tridiagonal_generator(death, birth)


def mean_first_passage(A):
    """Mean time to absorption from every transient state: tau = (-A)^{-1} 1.

    A: one generator (N, N) -> tau of shape (N,); a stack (M, N, N) -> shape (M, N).
    """
    if A.ndim == 2:
        return np.linalg.solve(-A, np.ones(A.shape[0]))
    return np.linalg.solve(-A, np.ones(A.shape[:-1] + (1,)))[..., 0]


def mean_lifetime(F, N, koff0, dx_off, kon0, dx_on, lambda0, lambda1, lambda2, kBT=KBT):
    """Mean lifetime from every initial n0 = 1..N (index n0 - 1) at force F."""
    return mean_first_passage(
        cfdr_generator(F, N, koff0, dx_off, kon0, dx_on, lambda0, lambda1, lambda2, kBT)
    )
