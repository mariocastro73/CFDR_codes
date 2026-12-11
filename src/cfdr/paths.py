"""Repository locations, so scripts run from any working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def results_dir(name: str) -> Path:
    """Return results/<name>/, creating it if needed."""
    path = RESULTS / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def synthetic_dataset(tag: str) -> Path:
    """Path of a lifetime/n(t) synthetic dataset written by scripts 23 or 30.

    Tags such as ``const``, ``ramp_s3`` come from 23_synthetic_protocols; tags that
    contain ``_sr`` (sliding-rebinding generated data) come from 30_sr_lifetime_crossfit.
    """
    producer = "30_sr_lifetime_crossfit" if "_sr" in tag else "23_synthetic_protocols"
    return results_dir(producer) / f"data_{tag}.npz"
