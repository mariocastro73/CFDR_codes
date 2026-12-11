"""Maximum-likelihood chi2 of CFDR on the Choi et al. data: full model and nested null lambda1 = 0.

Paper result: reply point R3.4 (the force-induced recruitment term lambda1 is required: the
lambda1 = 0 null, with lambda0 and lambda2 free, fits much worse), N = 5; plus the full model with
N = 8 and 10 for OVA. Uses the ML chi2 rather than the best posterior sample of script 40 (which
is not the minimum and can violate the nesting). Same likelihood, bounds and optimiser as
50_choi_model_comparison.py.
Starts: the 3 best of every 200th sample of the script-40 chains (<pair>_N<N>_full.npz and, for
the null, <pair>_N5_lam1.npz), plus for the null the full-model starts with lambda1 set to 0.

Usage: OMP_NUM_THREADS=1 uv run python scripts/51_choi_nested_ml.py   (needs script 40 output)
Outputs (results/51_choi_nested_ml/):
  nested_ml.csv   pair, N, model (full or lambda1=0), k, chi2, params (best-fit vector in the
                  sampled coordinates; lambda1 omitted for the null)
  nested_ml.txt   text version
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr.paths import RESULTS, results_dir

_spec = importlib.util.spec_from_file_location(
    "choi_model_comparison", Path(__file__).with_name("50_choi_model_comparison.py")
)
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

RUNS = (("OVA", (5, 8, 10)), ("A2", (5,)), ("G4", (5,)), ("E1", (5,)))


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    out_dir = results_dir(Path(__file__).stem)
    chains_dir = RESULTS / "40_choi_bayesian_fit"
    out = ["pair N | ML chi2 full | ML chi2 lambda1=0"]
    rows = []
    for name, Ns in RUNS:
        Fd, Td, Sd = C.load_pair(name)
        for N in Ns:

            def tau_full(F, u, N=N):
                return C.tau_cfdr(F, u, N)

            def tau_null(F, v, N=N):  # v = u without lambda1
                return C.tau_cfdr(F, np.concatenate([v[:5], [0.0], v[5:]]), N)

            def path(model, N=N, name=name):
                return chains_dir / f"Naive_OT1_and_{name}_N{N}_{model}.npz"

            sf = C.best_samples(path("full"), Fd, Td, Sd, f=tau_full)
            rf = C.fit(tau_full, sf, Fd, Td, Sd)
            rows.append(dict(pair=name, N=N, model="full", k=7, chi2=rf[0], params=_fmt(rf[1])))
            s = ""
            if N == 5:
                s0 = [
                    np.delete(x, 5)
                    for x in C.best_samples(path("lam1"), Fd, Td, Sd, f=tau_full)
                    + C.best_samples(path("full"), Fd, Td, Sd, f=tau_full, l1zero=True)
                ]
                r0 = C.fit(tau_null, s0, Fd, Td, Sd)
                s = f"{r0[0]:.1f}"
                # Nesting: the full model can never fit worse than its lambda1 = 0 restriction.
                assert r0[0] >= rf[0] - 1e-6
                rows.append(
                    dict(pair=name, N=N, model="lambda1=0", k=6, chi2=r0[0], params=_fmt(r0[1]))
                )
            out.append(f"{name} {N} | {rf[0]:.2f} | {s}")
            print(out[-1], flush=True)
    pd.DataFrame(rows).to_csv(out_dir / "nested_ml.csv", index=False)
    (out_dir / "nested_ml.txt").write_text("\n".join(out) + "\n")


def _fmt(x):
    return " ".join(f"{v:.6g}" for v in x)


if __name__ == "__main__":
    main()
