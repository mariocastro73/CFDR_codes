"""Small I/O helpers shared by the synthetic-data scripts."""

from pathlib import Path

import yaml


def load_config(path):
    """Load a YAML file (model/simulation/inference configuration)."""
    with open(path) as f:
        return yaml.safe_load(f)


def save_csv(df, path, index=False):
    """Write a DataFrame to CSV, creating the parent folder if needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
