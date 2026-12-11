"""Synthetic contact-count trajectories with the MD sampling design (scripts 17 and 21).

Each trajectory starts at n = N0 contacts with NTRUE binding sites and is recorded on the MD frame
grid (MD.DT ns) under a step-wise constant force; it is truncated at absorption (n = 0 kept).
Units: pN, ns, nm.
"""

import numpy as np

from cfdr import md_data as MD
from cfdr.ramp import gen_matrix

KBT = 4.114  # pN nm
NTRUE = 6  # number of binding sites of the synthetic system
N0 = 3  # initial contacts, as in both MD trajectories
NFR = 600  # frames per trajectory (2 ns)
# Close to the catch-const posterior medians (experimental-scale lambda2 prior).
TRUE = dict(koff0=1.7, dx_off=0.09, kon0=6.0, dx_on=0.03, lambda0=0.6, lambda1=0.07, lambda2=0.5)


def simulate(Fbar, p, rng, dt=MD.DT):
    """Exact Gillespie path with F constant within each frame step; returns n at the frame times.

    The waiting time is restarted at every frame, which is exact because the chain is memoryless.
    """
    n = N0
    out = [n]
    for F in Fbar:
        M = gen_matrix(F, NTRUE, p, KBT)
        t = 0.0
        while True:
            r = -M[n, n]
            if r <= 0:
                break
            t += rng.exponential(1 / r)
            if t > dt:
                break
            pr = np.maximum(M[:, n], 0)
            pr[n] = 0
            n = rng.choice(NTRUE + 1, p=pr / pr.sum())
            if n == 0:
                break
        out.append(n)
        if n == 0:
            break
    return np.array(out)


def designs():
    """Step-force sequences per design: the three MD force fits (one trajectory each) and multiF.

    multiF: 30 trajectories, 5 at each constant force 20, 40, ..., 120 pN.
    """
    D = {}
    for c, k in (("slip", "ramp"), ("catch", "const"), ("catch", "sat")):
        d = MD.load(c)
        Ff, _ = MD.force_model(d, k)
        t = np.arange(NFR + 1) * MD.DT
        D[f"md_{c}_{k}"] = [Ff(0.5 * (t[1:] + t[:-1]))]
    D["multiF"] = [np.full(NFR, F) for F in (20, 40, 60, 80, 100, 120) for _ in range(5)]
    return D
