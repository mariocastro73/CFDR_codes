"""Bayesian fit of CFDR to published TCR-pMHC force-lifetime data (Choi et al., Nat Commun 2023).

Paper result: reply point R3.4 (CFDR reproduces the measured catch-slip mean lifetimes).
Data: data/choi2023/<name>.txt (mean force pN, mean lifetime s, SEM s), from
github.com/Chengzhulab/Catch-bond-model_TCR-pMHC. Only mean lifetimes are fitted.

Model: exact finite-N mean lifetime (cfdr.mfpt) starting from n0 = N (default N = 5).
Likelihood: Gaussian on each mean lifetime with sd = max(SEM, 0.05 * mean) (some SEM are 0).
Priors (declared for these data, not the synthetic-study priors):
  log koff0 ~ N(0, 2^2) [s^-1], dx_off, dx_on ~ U(0.01, 2) nm, log kon0 ~ N(log 0.2, 2^2),
  lambda0, lambda1 ~ HalfNormal(20), lambda2 ~ U(0.001, 1).
Models (--models, comma separated):
  full  all 7 parameters;
  lam0  lambda0 = lambda1 = 0 (slip contacts plus force-decreasing rebinding only);
  lam1  lambda1 = 0 (lambda0, lambda2 free), the nested null used by 51_choi_nested_ml.py.
Sampler: adaptive random-walk Metropolis-Hastings, 4 chains (seeds 11, 18, 25, 32), first half
discarded; Rhat reported (computed on the sampled, partly log-transformed coordinates).

Usage:
  OMP_NUM_THREADS=1 uv run python scripts/40_choi_bayesian_fit.py NAME [--n-iter 60000] [--N 5]
      [--models full,lam0] [--n-procs 4] [--quick]
Paper runs (about 1 min per model with 4 processes):
  for p in OVA A2 G4 E1; do
    uv run python scripts/40_choi_bayesian_fit.py Naive_OT1_and_$p
    uv run python scripts/40_choi_bayesian_fit.py Naive_OT1_and_$p --models lam1
  done
  for N in 8 10; do uv run python scripts/40_choi_bayesian_fit.py Naive_OT1_and_OVA --N $N; done
50_choi_model_comparison.py needs <pair>_N5_full.npz; 51_choi_nested_ml.py needs <pair>_N5_full,
<pair>_N5_lam1 and Naive_OT1_and_OVA_N{8,10}_full.
--quick: n_iter = 3000 (smoke test only).

Outputs (results/40_choi_bayesian_fit/), with tag = <name>_N<N>_<model>:
  <tag>.npz            chains (4 x n_iter/2 x 7, sampled coordinates), rhat, band, data
                       (reloaded by scripts 50 and 51)
  <tag>_posterior.csv  parameter, unit, q05, median, q95, mean, sd, rhat
  <tag>_band.csv       force_pN, lifetime_q05_s, lifetime_median_s, lifetime_q95_s
  <tag>_fit.csv        model, N, n_points, max_rhat, loglik, chi2 (best of the thinned samples),
                       force_peak_pN, lifetime_peak_s, lifetime_F0_s (posterior median curve)
  <name>_data.csv      force_pN, lifetime_s, sem_s, sd_used_s
  <name>_N<N>[_<models>].txt   text summary (suffix only when models != full,lam0)
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from cfdr.mfpt import mean_lifetime
from cfdr.paths import DATA, results_dir

KBT = 4.114
PN = ["koff0", "dx_off", "kon0", "dx_on", "lambda0", "lambda1", "lambda2"]
UNITS = ["1/s", "nm", "1/s", "nm", "1/s", "1/(s pN)", "1/pN"]


def load_choi(name):
    """Mean force, mean lifetime and the sd used in the likelihood (SEM floored at 5 %)."""
    d = np.loadtxt(DATA / "choi2023" / f"{name}.txt")
    return d[:, 0], d[:, 1], np.maximum(d[:, 2], 0.05 * d[:, 1]), d[:, 2]


def tau_n0(F, p, N):
    """Exact mean lifetime from n0 = N."""
    return mean_lifetime(F, N, *p, kBT=KBT)[N - 1]


def phys(u, model):
    """Sampled coordinates -> physical parameters (log for koff0, kon0; lambdas zeroed by model)."""
    return np.array(
        [
            np.exp(u[0]),
            u[1],
            np.exp(u[2]),
            u[3],
            0 if model == "lam0" else u[4],
            0 if model in ("lam0", "lam1") else u[5],
            u[6],
        ]
    )


def log_post(u, model, data):
    N, Fd, Td, Sd = data
    if not (
        0.01 <= u[1] <= 2 and 0.01 <= u[3] <= 2 and u[4] >= 0 and u[5] >= 0 and 0.001 <= u[6] <= 1
    ):
        return -np.inf
    lp = stats.norm.logpdf(u[0], 0, 2) + stats.norm.logpdf(u[2], np.log(0.2), 2)
    if model in ("full", "lam1"):
        # The full prior on both lambdas is kept for lam1, so the lambda1 coordinate is sampled
        # from its prior and does not enter the likelihood.
        lp += stats.halfnorm.logpdf(u[4], scale=20) + stats.halfnorm.logpdf(u[5], scale=20)
    p = phys(u, model)
    try:
        mu = np.array([tau_n0(F, p, N) for F in Fd])
    except np.linalg.LinAlgError:
        return -np.inf
    if not np.all(np.isfinite(mu)) or np.any(mu <= 0):
        return -np.inf
    return lp + stats.norm.logpdf(Td, mu, Sd).sum()


def draw(rng):
    """Over-dispersed starting point."""
    return np.array(
        [
            rng.normal(0, 1.5),
            rng.uniform(0.05, 1),
            rng.normal(np.log(0.2), 1.5),
            rng.uniform(0.05, 1),
            abs(rng.normal(0, 0.5)),
            abs(rng.normal(0, 0.5)),
            rng.uniform(0.01, 0.5),
        ]
    )


def amh(args):
    """One adaptive MH chain; returns (second half of the chain, last log posterior)."""
    seed, model, n_iter, data = args
    rng = np.random.default_rng(seed)
    u = draw(rng)
    lp = log_post(u, model, data)
    while not np.isfinite(lp):
        u = draw(rng)
        lp = log_post(u, model, data)
    k = 7
    ch = np.empty((n_iter, k))
    C = np.diag([0.3, 0.1, 0.3, 0.1, 0.1, 0.1, 0.05]) ** 2
    sc = 2.38**2 / k
    blk = 0
    L = np.linalg.cholesky(C)
    for i in range(n_iter):
        # Adapt during the first half only: scale every 100 steps toward 25 % acceptance,
        # proposal covariance every 400 steps from the second half of the history.
        if i < n_iter // 2 and i > 0 and i % 100 == 0:
            sc *= np.exp(np.clip(blk / 100 - 0.25, -0.2, 0.2) * 2)
            blk = 0
            if i >= 400 and i % 400 == 0:
                C = np.cov(ch[i // 2 : i].T) + 1e-8 * np.eye(k)
            try:
                L = np.linalg.cholesky(sc * C + 1e-8 * np.eye(k))
            except np.linalg.LinAlgError:
                pass
        pr = u + L @ rng.standard_normal(k)
        lpp = log_post(pr, model, data)
        if np.log(rng.random()) < lpp - lp:
            u, lp = pr, lpp
            blk += 1
        ch[i] = u
    return ch[n_iter // 2 :], lp


def rhat(x):
    """Gelman-Rubin Rhat per coordinate; x has shape (chains, draws, k)."""
    n = x.shape[1]
    W = x.var(1, ddof=1).mean(0)
    B = n * x.mean(1).var(0, ddof=1)
    return np.sqrt(((n - 1) / n * W + B / n) / np.maximum(W, 1e-300))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("name", help="data file stem in data/choi2023, e.g. Naive_OT1_and_OVA")
    ap.add_argument("--n-iter", type=int, default=60000, help="MH iterations per chain")
    ap.add_argument("--N", type=int, default=5, help="number of contacts (n0 = N)")
    ap.add_argument("--models", default="full,lam0", help="comma list of full, lam0, lam1")
    ap.add_argument("--n-procs", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="n_iter = 3000")
    a = ap.parse_args()
    n_iter = 3000 if a.quick else a.n_iter
    name, N = a.name, a.N
    out_dir = results_dir(Path(__file__).stem)
    Fd, Td, Sd, sem = load_choi(name)
    data = (N, Fd, Td, Sd)
    pd.DataFrame({"force_pN": Fd, "lifetime_s": Td, "sem_s": sem, "sd_used_s": Sd}).to_csv(
        out_dir / f"{name}_data.csv", index=False
    )
    out = [f"{name}: points F={Fd.tolist()} tau={Td.tolist()}"]
    Fg = np.linspace(0, Fd.max() * 1.1, 60)
    models = a.models.split(",")
    for model in models:
        tag = f"{name}_N{N}_{model}"
        with Pool(a.n_procs) as pool:
            R = pool.map(amh, [(11 + 7 * c, model, n_iter, data) for c in range(4)])
        chs = np.array([r[0] for r in R])
        rh = rhat(chs)
        flat = chs.reshape(-1, 7)
        P = np.array([phys(u, model) for u in flat[::20]])
        pred = np.array([[tau_n0(F, p, N) for F in Fg] for p in P[::5]])
        lo, med, hi = np.percentile(pred, [5, 50, 95], 0)
        # Best of a thinned set of samples (not the ML point; see 51_choi_nested_ml.py).
        mp = phys(flat[np.argmax([log_post(u, model, data) for u in flat[::50]]) * 50], model)
        mu = np.array([tau_n0(F, mp, N) for F in Fd])
        chi2 = (((Td - mu) / Sd) ** 2).sum()
        loglik_max = stats.norm.logpdf(Td, mu, Sd).sum()
        out.append(
            f"\n== {model}: max Rhat={rh.max():.3f}; best-sample loglik={loglik_max:.2f}, "
            f"chi2={chi2:.1f} (n={len(Fd)})"
        )
        rows = []
        for j, k in enumerate(PN):
            q = np.percentile(P[:, j], [5, 50, 95])
            out.append(
                f"  {k:8s} 5/50/95% = {q[0]:.4g} / {q[1]:.4g} / {q[2]:.4g}   Rhat={rh[j]:.3f}"
            )
            rows.append((k, UNITS[j], *q, P[:, j].mean(), P[:, j].std(ddof=1), rh[j]))
        out.append(
            f"  predicted tau peak (posterior median curve): F*={Fg[med.argmax()]:.1f} pN, "
            f"tau*={med.max():.3f} s; tau(0)={med[0]:.3f}"
        )
        np.savez_compressed(
            out_dir / f"{tag}.npz",
            chains=chs, rhat=rh, Fg=Fg, lo=lo, med=med, hi=hi, Fd=Fd, Td=Td, Sd=Sd,
            loglik_max=loglik_max,
        )  # fmt: skip
        cols = ["parameter", "unit", "q05", "median", "q95", "mean", "sd", "rhat"]
        pd.DataFrame(rows, columns=cols).to_csv(out_dir / f"{tag}_posterior.csv", index=False)
        pd.DataFrame(
            {"force_pN": Fg, "lifetime_q05_s": lo, "lifetime_median_s": med, "lifetime_q95_s": hi}
        ).to_csv(out_dir / f"{tag}_band.csv", index=False)
        fit = dict(
            model=model, N=N, n_points=len(Fd), max_rhat=rh.max(), loglik=loglik_max, chi2=chi2,
            force_peak_pN=Fg[med.argmax()], lifetime_peak_s=med.max(), lifetime_F0_s=med[0],
        )  # fmt: skip
        pd.DataFrame([fit]).to_csv(out_dir / f"{tag}_fit.csv", index=False)
    suffix = "" if models == ["full", "lam0"] else "_" + "_".join(models)
    (out_dir / f"{name}_N{N}{suffix}.txt").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
