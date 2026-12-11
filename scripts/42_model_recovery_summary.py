"""Summary of model recovery by AIC (reply point R3.5; SM model-recovery table).

Lifetimes only: best AIC among CFDR, TSTP (scripts/28) and SR (scripts/30 `fwd`) for every
dataset, counted separately for CFDR-generated and SR-generated (tag contains `_sr`) data.
Full n(t): CFDR vs SR for SR-generated (scripts/31) and CFDR(N=2)-generated (scripts/32) data,
with the range of |dAIC|.

Usage:
    uv run python scripts/42_model_recovery_summary.py      (seconds)

Outputs (results/42_model_recovery_summary/):
    model_recovery.txt           the summary lines printed to stdout
    model_recovery_counts.csv    generator, data_type, best_model, count, n_datasets,
                                 abs_dAIC_min, abs_dAIC_max (|AIC_cfdr - AIC_sr|, n(t) only)
    model_recovery_datasets.csv  per dataset: generator, data_type, dataset, aic_cfdr, aic_tstp,
                                 aic_sr, best_model
"""

import argparse
import collections
from pathlib import Path

import numpy as np
import pandas as pd

from cfdr.crossfit import load_json
from cfdr.paths import RESULTS, results_dir

DIR28 = RESULTS / "28_lifetime_cfdr_vs_tstp"
DIR30 = RESULTS / "30_sr_lifetime_crossfit"
NT_DIRS = (
    (RESULTS / "31_sr_nt_crossfit", "SR-generated", "sr"),
    (RESULTS / "32_cfdr_nt_reverse_crossfit", "CFDR(N=2)-generated", "cfdr_N2"),
)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    out_dir = results_dir(Path(__file__).stem)
    lines, rows, counts = [], [], []

    # Lifetimes only: counters keep first-seen order, as in the printed dicts of the paper run.
    cnt = {"cfdr_gen": collections.Counter(), "sr_gen": collections.Counter()}
    for f in sorted(DIR28.glob("fit_*.json")):
        tag = f.stem[len("fit_") :]
        d = load_json(f)
        aic = {"cfdr": d["cfdr"]["aic"], "tstp": d["tstp"]["aic"]}
        sr = DIR30 / f"sr_fit_{tag}.json"
        if sr.exists():
            aic["sr"] = load_json(sr)["aic"]
        gen = "sr_gen" if "_sr" in tag else "cfdr_gen"
        best = min(aic, key=aic.get)
        cnt[gen][best] += 1
        rows.append(
            dict(
                generator=gen[: -len("_gen")],
                data_type="lifetimes",
                dataset=tag,
                aic_cfdr=aic["cfdr"],
                aic_tstp=aic["tstp"],
                aic_sr=aic.get("sr", np.nan),
                best_model=best,
            )
        )
    lines.append(
        f"lifetimes only, best AIC: CFDR-generated {dict(cnt['cfdr_gen'])}; "
        f"SR-generated {dict(cnt['sr_gen'])}"
    )
    for gen, c in cnt.items():
        for model, k in c.items():
            counts.append(
                dict(
                    generator=gen[: -len("_gen")],
                    data_type="lifetimes",
                    best_model=model,
                    count=k,
                    n_datasets=sum(c.values()),
                )
            )

    # Full n(t): CFDR vs SR.
    for folder, label, gen in NT_DIRS:
        files = sorted(folder.glob("fit_*.json"))
        if not files:
            continue
        ds = [(load_json(f)["cfdr"]["aic"], load_json(f)["sr"]["aic"]) for f in files]
        win = [c < s for c, s in ds]
        dif = [abs(c - s) for c, s in ds]
        lines.append(
            f"n(t), {label}: n={len(ds)}, CFDR best in {sum(win)}, SR best in "
            f"{len(ds) - sum(win)}; |dAIC| {min(dif):.0f}-{max(dif):.0f}"
        )
        for f, (c, s), w in zip(files, ds, win, strict=True):
            rows.append(
                dict(
                    generator=gen,
                    data_type="n(t)",
                    dataset=f.stem[len("fit_") :],
                    aic_cfdr=c,
                    aic_tstp=np.nan,
                    aic_sr=s,
                    best_model="cfdr" if w else "sr",
                )
            )
        for model, k in (("cfdr", sum(win)), ("sr", len(ds) - sum(win))):
            counts.append(
                dict(
                    generator=gen,
                    data_type="n(t)",
                    best_model=model,
                    count=k,
                    n_datasets=len(ds),
                    abs_dAIC_min=min(dif),
                    abs_dAIC_max=max(dif),
                )
            )

    (out_dir / "model_recovery.txt").write_text("\n".join(lines))
    pd.DataFrame(counts).to_csv(out_dir / "model_recovery_counts.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "model_recovery_datasets.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
