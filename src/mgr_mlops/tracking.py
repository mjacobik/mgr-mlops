"""MLflow setup: local SQLite backend + artifact folder under ``paths.mlruns``."""

from __future__ import annotations

import subprocess
from pathlib import Path


def setup_mlflow(mlruns_dir: Path, experiment_name: str) -> str:
    """Point MLflow at ``<mlruns_dir>/mlflow.db`` and select/create the experiment.

    Returns
    -------
    str
        The experiment id.
    """
    import mlflow

    mlruns_dir = mlruns_dir.resolve()
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{mlruns_dir / 'mlflow.db'}")
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is not None:
        mlflow.set_experiment(experiment_name)
        return exp.experiment_id
    exp_id = mlflow.create_experiment(
        experiment_name, artifact_location=(mlruns_dir / "artifacts").as_uri()
    )
    mlflow.set_experiment(experiment_name)
    return exp_id


def git_commit() -> str:
    """Current git commit hash, or ``"unknown"`` outside a repository."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
