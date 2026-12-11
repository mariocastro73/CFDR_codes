"""Contact counts n(t) from the frames of a published steered-MD movie.

Input: a folder of frames frame_000001.jpg, ... extracted from Video S3 (Pep20, catch) or
Video S4 (HIV, slip) of Sibener et al., Cell 174:672 (2018), doi:10.1016/j.cell.2018.06.017
(movies and frames are not in this repository; see README). Requires the `tesseract` binary.
Paper: SM section "CFDR applied to contact counts from published MD movies" (extraction).

Usage: OMP_NUM_THREADS=1 uv run python scripts/00_md_movie_counts.py FRAMES_DIR --case catch
Outputs (results/00_md_movie_counts/):
  counts_<case>.csv   x_A, bond count for each of the nine (dmax, tol) settings, file.
  summary_<case>.csv  x_A, n_median, n_min, n_clean, file; same format as
                      data/md/hbonds_summary_<case>_v2_clean.csv, which the MD scripts read.
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from cfdr import movie
from cfdr.paths import results_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("frames", type=Path, help="folder with frame_*.jpg")
    ap.add_argument("--case", required=True, choices=("catch", "slip"))
    ap.add_argument("--n-procs", type=int, default=None, help="default: all cores")
    a = ap.parse_args()
    files = sorted(str(p) for p in a.frames.glob("frame_*.jpg"))
    if not files:
        raise SystemExit(f"no frame_*.jpg in {a.frames}")
    with Pool(a.n_procs) as pool:
        rows = pool.map(movie.count_frame, files)
    cols = [f"dmax{d}_tol{t}" for d, t in movie.PARAMS]
    d = pd.DataFrame(rows, columns=["x_A", *cols, "file"])
    out = results_dir(Path(__file__).stem)
    d.to_csv(out / f"counts_{a.case}.csv", index=False)
    c = d[cols]
    s = pd.DataFrame({"x_A": d.x_A, "n_median": c.median(axis=1).astype(int),
                      "n_min": c.min(axis=1), "file": d.file})
    s.insert(3, "n_clean", movie.clean(s.n_min.values))
    s.to_csv(out / f"summary_{a.case}.csv", index=False)
    print(f"{len(s)} frames, max n_clean {s.n_clean.max()}, written to {out}")


if __name__ == "__main__":
    main()
