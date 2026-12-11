"""Numerical tests A-F for cfdr.ramp (ODE, thinning simulator, ramp likelihood).

Run: uv run pytest -q tests/test_ramp.py
"""

import time

import numpy as np
import pandas as pd
from scipy.integrate import quad

from cfdr import rates as R
from cfdr.likelihood import path_log_likelihood
from cfdr.paths import DATA
from cfdr.ramp import gen_matrix, ramp_loglik, ramp_moments, ramp_survival, simulate_ramp
from cfdr.simulate import simulate_trajectory

kBT, N, n0 = 4.114, 5, 5
P = dict(koff0=0.1, dx_off=0.5, kon0=0.02, dx_on=0.2, lambda0=0.0, lambda1=0.08, lambda2=0.08)
res = {}


def ok(name, cond, info=""):
    res[name] = bool(cond)
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)


def _run():
    # A conservation / positivity
    Fg, Pm = ramp_survival(1.0, 0.0, 60.0, N, n0, P, kBT)
    ok(
        "A_conservation",
        np.max(np.abs(Pm.sum(0) - 1)) < 1e-8 and Pm.min() > -1e-10,
        f"max|sum-1|={np.max(np.abs(Pm.sum(0) - 1)):.1e} min={Pm.min():.1e}",
    )

    # B N=1 analytic Bell-Evans
    P1 = dict(P)
    for kk in (0.1, 2.0):
        Fg, Pm = ramp_survival(kk, 1.0, 40.0, 1, 1, P1, kBT)
        S_an = np.exp(
            -np.array(
                [
                    quad(lambda F: P1["koff0"] * np.exp(F * P1["dx_off"] / kBT), 1.0, f)[0]
                    for f in Fg
                ]
            )
            / kk
        )
        ok(
            f"B_BellEvans_k={kk}",
            np.max(np.abs(Pm[1] - S_an)) < 1e-7,
            f"maxerr={np.max(np.abs(Pm[1] - S_an)):.1e}",
        )

    # C adiabatic limit: hazard = -principal eigenvalue of M_T(F)
    def adiabatic_meanF(kk, F0, Fmax):
        Fg = np.linspace(F0, Fmax, 4001)
        h = np.array(
            [-np.max(np.linalg.eigvals(gen_matrix(F, N, P, kBT)[1:, 1:]).real) for F in Fg]
        )
        H = np.concatenate([[0], np.cumsum(0.5 * (h[1:] + h[:-1]) * np.diff(Fg))]) / kk
        S = np.exp(-H)
        cdf = 1 - S
        return np.trapezoid(Fg * np.gradient(cdf, Fg), Fg) / cdf[-1]

    # Exact <F*> minus adiabatic (QSD hazard) must vanish ~ k * lag, with the initial-transient
    # time lag = tau_n0(F0) - 1/|lambda_1(F0)|
    F0c = 2.0
    MT = gen_matrix(F0c, N, P, kBT)[1:, 1:]
    e0 = np.zeros(N)
    e0[-1] = 1
    lag = float(np.ones(N) @ np.linalg.solve(-MT, e0)) + 1.0 / np.max(np.linalg.eigvals(MT).real)
    ratios = []
    for kk in (1e-3, 3e-3, 1e-2):
        Fg, Pm = ramp_survival(kk, F0c, 60.0, N, n0, P, kBT, nF=6001)
        _, mF, _ = ramp_moments(Fg, Pm)
        ratios.append((mF - adiabatic_meanF(kk, F0c, 60.0)) / kk)
        print(
            f"   C k={kk}: (exact-adiabatic)/k = {ratios[-1]:.3f} s ; predicted lag = {lag:.3f} s"
        )
    ok(
        "C_adiabatic_error_is_k_times_lag",
        abs(ratios[0] - lag) / lag < 0.15 and ratios[0] < ratios[-1] * 1.05 + 1,
        f"ratio(k=1e-3)={ratios[0]:.2f} lag={lag:.2f}",
    )

    # D k=0: time-form expm/MFPT vs existing simulate_trajectory
    rng = np.random.default_rng(1)
    for F in (5.0, 15.0):
        MT = gen_matrix(F, N, P, kBT)[1:, 1:]
        e0 = np.zeros(N)
        e0[n0 - 1] = 1
        mfpt = float(np.ones(N) @ np.linalg.solve(-MT, e0))
        lt = []
        for _ in range(3000):
            iv, ab = simulate_trajectory(F, n0, N, kBT, P, 1e6, rng)
            lt.append(iv[-1]["time_end"])
        lt = np.array(lt)
        se = lt.std() / np.sqrt(len(lt))
        ok(
            f"D_k0_MFPT_F={F}",
            abs(lt.mean() - mfpt) < 3.5 * se,
            f"exact={mfpt:.2f} sim={lt.mean():.2f}+-{se:.2f}",
        )
        # ramp simulator with k=0 (constant force), t_max large
        r = simulate_ramp(0.0, F, 3000, N, n0, P, kBT, 1e6, rng, Ffun=lambda t, F=F: F + 0 * t)
        lt2 = np.array([r["te"][r["traj"] == i].max() for i in range(3000)])
        se2 = lt2.std() / np.sqrt(3000)
        ok(
            f"D_rampsim_k0_F={F}",
            abs(lt2.mean() - mfpt) < 3.5 * se2,
            f"sim_ramp={lt2.mean():.2f}+-{se2:.2f}",
        )

    # E simulator vs ODE (KS on F*; censored -> +inf)
    for kk, F0 in [(0.05, 0.0), (0.5, 0.0), (5.0, 0.0), (0.5, 5.0), (20.0, 2.0)]:
        Fmax = 60.0
        t0 = time.time()
        nt = 20000
        r = simulate_ramp(kk, F0, nt, N, n0, P, kBT, (Fmax - F0) / kk, np.random.default_rng(7))
        el = time.time() - t0
        Fg, Pm = ramp_survival(kk, F0, Fmax, N, n0, P, kBT)
        cdf_ode = 1 - Pm[1:].sum(0)
        Fs_ = np.where(np.isnan(r["Fstar"]), np.inf, r["Fstar"])
        ecdf = np.searchsorted(np.sort(Fs_), Fg, side="right") / nt
        D = np.max(np.abs(ecdf - cdf_ode))
        crit = 1.63 / np.sqrt(nt)  # alpha=0.01
        ok(
            f"E_sim_vs_ODE_k={kk}_F0={F0}",
            D < crit,
            f"D={D:.4f} crit={crit:.4f} accept={r['accept_rate']:.2f} t_sim={el:.0f}s"
            f" absorbed_frac={cdf_ode[-1]:.3f}",
        )

    # F likelihood checks
    rng = np.random.default_rng(3)
    # F1 k=0 equals existing path_log_likelihood on constant-force CSV
    df = pd.read_csv(DATA / "synthetic" / "catch_trajectories.csv")
    df = df[df.force_value.isin([5.0, 20.0])]
    D0 = dict(
        n=df.n_start.values,
        Fs=df.F_start.values,
        Fe=df.F_end.values,
        dur=df.duration.values,
        evt=df.event_type.map({"death": 0, "birth": 1, "censored": 2}).values,
    )
    l_old = path_log_likelihood(df, P, N, kBT)
    l_new = ramp_loglik(D0, P, N, kBT)
    ok(
        "F1_k0_equals_existing",
        abs(l_old - l_new) < 1e-6 * abs(l_old),
        f"old={l_old:.6f} new={l_new:.6f}",
    )
    # F2 analytic hazard vs quadrature on random intervals (ramp)
    r = simulate_ramp(2.0, 1.0, 50, N, n0, P, kBT, 30.0, rng)
    l_an = ramp_loglik(r, P, N, kBT)

    def num_ll(r):
        tot = 0.0
        cols = (r["n"], r["ts"], r["te"], r["Fs"], r["Fe"], r["evt"])
        for n_, ts, te, Fs_, Fe_, ev in zip(*cols, strict=True):
            m = (Fe_ - Fs_) / (te - ts)

            def f(t, n_=n_, Fs_=Fs_, m=m, ts=ts):
                return R.total_exit_rate(int(n_), Fs_ + m * (t - ts), N, P, kBT)

            tot -= quad(f, ts, te, epsabs=1e-12, epsrel=1e-12)[0]
            if ev == 0:
                tot += np.log(R.death_rate(int(n_), Fe_, N, P["koff0"], P["dx_off"], kBT))
            if ev == 1:
                tot += np.log(
                    R.birth_rate(
                        int(n_),
                        Fe_,
                        N,
                        P["kon0"],
                        P["dx_on"],
                        kBT,
                        P["lambda0"],
                        P["lambda1"],
                        P["lambda2"],
                    )
                )
        return tot

    l_q = num_ll(r)
    ok(
        "F2_ramp_loglik_vs_quadrature",
        abs(l_an - l_q) < 1e-7 * abs(l_q),
        f"analytic={l_an:.8f} quad={l_q:.8f}",
    )
    # F3 score check: the true parameters maximise the expected loglik on a big sample
    r = simulate_ramp(1.0, 0.0, 4000, N, n0, P, kBT, 60.0, rng)
    base = ramp_loglik(r, P, N, kBT)
    worse = 0
    for nm in ("koff0", "kon0", "dx_off", "dx_on", "lambda1", "lambda2"):
        for s in (0.8, 1.25):
            q = dict(P)
            q[nm] = P[nm] * s
            worse += ramp_loglik(r, q, N, kBT) < base
    ok("F3_truth_beats_perturbed", worse >= 11, f"{worse}/12 perturbations lower loglik")

    return res


def test_ramp_numerics():
    r = _run()
    assert all(r.values()), [k for k, v in r.items() if not v]
