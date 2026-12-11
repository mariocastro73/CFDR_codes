# CFDR inference code

Code for the inference results of the paper on the CFDR model (cooperative force-driven
recruitment) of catch bonds. The bond is a birth-death chain of `n` load-sharing contacts out of
`N`, absorbed at `n = 0` (rupture):

- death `n -> n-1`: `n koff0 exp(F dx_off / (n kBT))`
- birth `n -> n+1`: `(N - n) kon0 exp(-F dx_on / kBT) + lambda(F)`, with
  `lambda(F) = (lambda0 + lambda1 F) exp(-lambda2 F)` (force-induced recruitment)

Units: force pN, distance nm, time s (MD analyses: ns), `kBT = 4.114 pN nm`.

This repository contains only the computations. Figures are not drawn here; every script writes
tidy CSV files from which the paper figures and tables can be redrawn without rerunning the
inference.

## Install

Requires [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync           # creates .venv with Python >= 3.12 and the dependencies
uv run pytest -q  # about 15 s
```

The package `cfdr` (in `src/cfdr/`) is installed in editable mode; scripts import it directly.

## Layout

```
src/cfdr/     model, simulation, likelihoods, samplers, movie frame analysis
scripts/      NN_name.py: one analysis per script, numbered in run order
configs/      YAML settings of the synthetic constant-force study (catch, slip, priors)
data/
  synthetic/  catch_trajectories.csv: the synthetic dataset used in the paper (output of 01)
  md/         contact counts from the steered-MD movies (hbonds_summary_{catch,slip}_v2_clean.csv)
  choi2023/   mean lifetimes of TCR-pMHC pairs, Choi et al., Nat Commun 2023
              (github.com/Chengzhulab/Catch-bond-model_TCR-pMHC)
results/      results/<script stem>/*.csv, created by the scripts
tests/        pytest suite
```

## Running

Run every script from the repository root with `uv run python scripts/<name>.py`. Every script
has `--help`. Defaults reproduce the paper runs (same seeds, iteration and replicate counts),
except where noted below. Scripts that use process pools accept `--n-procs`; set
`OMP_NUM_THREADS=1` so that numpy does not oversubscribe the cores:

```bash
export OMP_NUM_THREADS=1
```

Long scripts accept `--quick`: fewer iterations or replicates, same output files. Use it to
check that the pipeline runs; quick results are not the paper numbers.

Results are deterministic: every random stream is seeded from fixed values (config `seed`,
replicate index, chain index) listed in each script's docstring. Bitwise reproducibility
also requires the same dependency versions and platform.

### Order and dependencies

| step | command | runtime (default) | needs |
|---|---|---|---|
| MD contact counts | `scripts/00_md_movie_counts.py FRAMES_DIR --case {catch,slip}` | minutes per movie | movie frames, `tesseract` (see below) |
| synthetic data | `scripts/01_generate_synthetic_data.py` | seconds | |
| HMC fit | `scripts/03_fit_synthetic_hmc.py` | ~30 s | `data/synthetic/catch_trajectories.csv` |
| PPC | `scripts/05_posterior_predictive_check.py` | ~10 s | 03 |
| phase diagrams | `scripts/07_phase_diagrams.py --n-procs 5` | ~2 min | |
| constant-force designs | `scripts/10_constant_force_designs.py` | tens of minutes (20 procs) | |
| ramp recovery | `scripts/11_ramp_recovery.py` | tens of minutes | |
| MD fits | `scripts/14_...py` ... `22_...py` | 8 s (15) to ~1 h each | `data/md/` |
| MD empirical rates | `scripts/33_md_empirical_rates.py` | 1 s | `data/md/` |
| protocol fits | `scripts/23_synthetic_protocols.py {const,ramp,sat,v5} [--seed S]` | minutes per dataset | |
| lifetimes-only fits | `scripts/27_lifetimes_only_fit.py {const,ramp,sat} [--seed S]` | minutes per dataset | 23 (same tag) |
| replicate summaries | `scripts/25_...`, `26_...`, `44_...` | seconds | 23 seeds 1-10 (+27 for 44) |
| coverage study | `scripts/run_coverage_study.sh` | hours | |
| lifetime cross-fits | `scripts/28_lifetime_cfdr_vs_tstp.py TAG...`, `scripts/30_sr_lifetime_crossfit.py fwd TAG...` | ~10 min per dataset | 23 / 30 gen |
| SR datasets | `scripts/30_sr_lifetime_crossfit.py gen const PROTO SEED` | seconds | 30 fwd const |
| n(t) cross-fits | `scripts/31_sr_nt_crossfit.py PROTO SEED`, `scripts/32_cfdr_nt_reverse_crossfit.py PROTO SEED` | tens of minutes | 30 fwd const (31) |
| model recovery | `scripts/42_model_recovery_summary.py` | 1 s | 28, 30, 31, 32 |
| protocol phase diagrams | `scripts/52_protocol_phase_diagrams.py [--n-procs 24]` | ~1.5 h (24 procs); `--quick` 4 min | |
| protocol PPC | `scripts/53_protocol_ppc.py {const,ramp,sat}` | seconds | 23 (same tag) |
| MD design studies | `scripts/34_design_study.py [--total-ns 400]`, `35_...`, `36_...`, `37_...` | 20 s to ~10 min | |
| exact-lifetime checks | `scripts/38_...`, `39_...`, `43_... --seed {1,2,3}`, `45_...`, `46_...`, `48_...` | seconds | |
| Choi fits | `scripts/40_choi_bayesian_fit.py Naive_OT1_and_<PAIR>` (see its docstring for the full loop) | ~1 min per model | `data/choi2023/` |
| Choi ML comparisons | `scripts/50_choi_model_comparison.py`, `scripts/51_choi_nested_ml.py` | 4 min, 2 min | 40 |

Runtimes are wall times on a multi-core workstation; for the long scripts they are estimates
scaled from `--quick` runs.

Notes on defaults:

- `35_design_lambda_curve.py`: the default `--n-iter 6000` is the original script default; the
  paper run used `--n-iter 150000`.
- `26_variability_table.py` uses replicate seeds up to `--max-seed 10` (the paper table). The
  coverage study adds seeds 11-30, which the table does not use.
- `01_generate_synthetic_data.py` writes to `results/01_generate_synthetic_data/`; it reproduces
  `data/synthetic/catch_trajectories.csv` byte for byte.

## Contact counts from the MD movies

`data/md/` holds the hydrogen-bond counts `n(t)` extracted from two steered-MD movies of
Sibener et al., *Cell* 174:672 (2018), doi:[10.1016/j.cell.2018.06.017](https://doi.org/10.1016/j.cell.2018.06.017):
Video S3 (TCR55-Pep20, catch bond) and Video S4 (TCR55-HIV, slip bond), in the article's
Supplemental Information. The movies and their frames are not in this repository. To rebuild
the counts:

1. Download Videos S3 and S4 from the Supplemental Information of the article.
2. Extract every frame as JPEG (600 frames of 1920x1080 per movie), e.g.
   `mkdir frames_catch && ffmpeg -i <video_S3>.mp4 frames_catch/frame_%06d.jpg`.
   The pixel thresholds assume this resolution; JPEG encoder settings may shift a few counts.
3. Install `tesseract` (OCR of the pulling coordinate printed on each frame) and run
   `OMP_NUM_THREADS=1 uv run python scripts/00_md_movie_counts.py frames_catch --case catch`
   (and likewise for `slip`).

The output `results/00_md_movie_counts/summary_<case>.csv` has the format of
`data/md/hbonds_summary_<case>_v2_clean.csv`: pulling coordinate `x_A` (Angstrom), median and
minimum bond count over nine clustering settings, and `n_clean`, the minimum count with
frame-to-frame steps clipped to +-1, which the MD scripts use. With our frames the catch
summary is reproduced exactly.

## Outputs

Every script writes to `results/<script stem>/`. CSV files have a header and units in the
column names (`force_pN`, `lifetime_s`, `koff0_per_s`, `dx_off_nm`, `lambda1_per_s_per_pN`,
`time_ns`, ...). Posterior results come as summaries (quantiles, mean, sd, Rhat, true value
when known) and, where needed, thinned draws. Markov chains that other scripts reload are also
stored as `.npz`. The `results/` folder is not distributed; the scripts create it.

## Tests

`uv run pytest -q` checks the likelihoods (path likelihood against matrix exponentials and
quadrature, lifetimes-only likelihood, MD frame likelihood, movie bond counting).

## License

MIT (see `LICENSE`).
