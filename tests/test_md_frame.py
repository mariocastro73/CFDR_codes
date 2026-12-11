import numpy as np
from scipy.linalg import expm

from cfdr import md_data as MD
from cfdr import md_frame as MF
from cfdr.ramp import gen_matrix

kBT = MF.KBT
P = dict(koff0=2.0, dx_off=0.05, kon0=0.5, dx_on=0.02, lambda0=0.0, lambda1=0.01, lambda2=0.02)


def test_conservation_nonneg():
    for F in (0, 50, 120):
        Q = expm(gen_matrix(F, 5, P, kBT) * 0.0033)
        assert np.allclose(Q.sum(0), 1) and Q.min() > -1e-12


def test_N1_analytic():
    p = dict(P)
    d = p["koff0"] * np.exp(30 * p["dx_off"] / kBT)
    n = [1, 1, 0]
    dt = 0.1
    ll = MF.frame_loglik(n, [30.0, 30.0], dt, p, 1)
    assert np.isclose(ll, -d * dt + np.log(1 - np.exp(-d * dt)))


def test_ctmc_composition():
    M = gen_matrix(60, 4, P, kBT)
    assert np.allclose(expm(M * 0.02), expm(M * 0.01) @ expm(M * 0.01))


def _gillespie(F, N, n0, p, dt, nfr, rng):
    M = gen_matrix(F, N, p, kBT)
    n = n0
    t = 0
    out = [n]
    nxt = dt
    while len(out) < nfr:
        if n == 0:
            out.append(0)
            continue
        rate = -M[n, n]
        t += rng.exponential(1 / rate)
        while len(out) < nfr and t > nxt:
            out.append(n)
            nxt += dt
        if len(out) >= nfr:
            break
        pr = np.maximum(M[:, n], 0)
        pr[n] = 0
        n = rng.choice(N + 1, p=pr / pr.sum())
    return np.array(out)


def test_truth_beats_perturbed():
    rng = np.random.default_rng(0)
    F, N, dt = 60.0, 4, 0.05
    tr = [_gillespie(F, N, 4, P, dt, 80, rng) for _ in range(30)]

    def L(p):
        return sum(MF.frame_loglik(x, np.full(len(x) - 1, F), dt, p, N) for x in tr)

    base = L(P)
    for k, f in (("koff0", 3), ("koff0", 1 / 3), ("kon0", 4), ("kon0", 0.25)):
        q = dict(P)
        q[k] *= f
        assert base > L(q), (k, f)


def test_data_and_force_models():
    for case in ("catch", "slip"):
        D = MD.load(case)
        assert np.abs(np.diff(D["n"])).max() <= 1 and D["n"][-1] == 0
    D = MD.load("slip")
    Fr, p = MD.force_model(D, "ramp")
    assert 90 < p["k"] < 110  # ~100 pN/ns
    D = MD.load("catch")
    Fc, p = MD.force_model(D, "const")
    assert 95 < p["F"] < 103  # ~99 pN
    Fs, p = MD.force_model(D, "sat")
    assert abs(Fs(10.0) - p["Finf"]) < 1e-6 and Fs(0.0) == 0
