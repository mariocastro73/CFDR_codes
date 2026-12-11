#!/bin/bash
# Coverage study for referee R2.4 (summarised by scripts/44_coverage_summary.py): paper design
# (constant force, 90 trajectories), 30000 iterations x 4 chains per fit.
# n(t) fits: seeds 1..10 come from the variability study (scripts/23 ... --seed 1..10), this
# script adds seeds 11..30. Lifetimes-only fits: seeds 6..30 here (1..5 run separately).
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
LOG=results/run_coverage_study_logs
mkdir -p "$LOG"
for s in $(seq 6 10); do
  uv run python scripts/27_lifetimes_only_fit.py const --seed "$s" --n-iter 30000 > "$LOG/life_s$s.log" 2>&1
done
for s in $(seq 11 30); do
  uv run python scripts/23_synthetic_protocols.py const --n-iter 30000 --seed "$s" > "$LOG/nt_s$s.log" 2>&1
  uv run python scripts/27_lifetimes_only_fit.py const --seed "$s" --n-iter 30000 > "$LOG/life_s$s.log" 2>&1
done
