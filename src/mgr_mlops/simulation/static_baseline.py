"""Static baseline (strategy ``static``, RQ1).

1. Tune hyperparameters once (train 2015Q1-2018Q4, validate 2019) unless frozen params exist.
2. ``f1_ref``: model with the frozen params trained on 2015Q1-2018Q4, mean Macro F1 over 2019.
3. Final model trained on 2015Q1-2019Q4 and scored quarter by quarter on 2020Q1-2023Q4
   without any retraining; ``recovery_time`` and ``cumulative_loss`` from AGENTS.md §3.
"""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from mgr_mlops.config import ExperimentConfig
from mgr_mlops.data.loader import QUARTER_COLUMN
from mgr_mlops.evaluation.metrics import (
    Recovery,
    cumulative_loss,
    quality_threshold,
    recovery_time,
)
from mgr_mlops.evaluation.plots import plot_f1_curve
from mgr_mlops.evaluation.quarterly import evaluate_by_quarter
from mgr_mlops.modeling.models import build_estimator, fit_estimator, save_estimator
from mgr_mlops.modeling.preprocessing import FeatureEncoder
from mgr_mlops.modeling.tuning import load_tuned_params, random_search
from mgr_mlops.simulation.splits import StaticSplits, static_splits
from mgr_mlops.tracking import git_commit, setup_mlflow


@dataclass
class StaticBaselineResult:
    """Outputs of one static-baseline run."""

    params: dict[str, Any]
    f1_ref: float
    threshold: float
    reference: pd.DataFrame  # per-quarter scores on the f1_ref quarters
    quarterly: pd.DataFrame  # per-quarter scores on the evaluation quarters
    recovery: Recovery
    cumulative_loss: float
    run_id: str


def _fit(
    cfg: ExperimentConfig, params: dict[str, Any], train: pd.DataFrame
) -> tuple[Any, FeatureEncoder]:
    enc = FeatureEncoder(cfg.features.categorical, cfg.features.active_numerical).fit(train)
    est = build_estimator(cfg.model.type, params, cfg.random_state)
    fit_estimator(est, cfg.model.type, enc.transform(train), train[cfg.target.column])
    return est, enc


def _score(
    cfg: ExperimentConfig, est: Any, enc: FeatureEncoder, df: pd.DataFrame, quarters: list[str]
) -> pd.DataFrame:
    part = df[df[QUARTER_COLUMN].isin(quarters)]
    return evaluate_by_quarter(
        est.predict,
        enc.transform(part),
        part[cfg.target.column],
        part[QUARTER_COLUMN],
        quarters,
        cfg.target.n_classes,
    )


def _tune(cfg: ExperimentConfig, df: pd.DataFrame, splits: StaticSplits, path: Path) -> None:
    import mlflow

    train = df[df[QUARTER_COLUMN].isin(splits.tune_train)]
    valid = df[df[QUARTER_COLUMN].isin(splits.tune_valid)]
    if cfg.tuning.sample_fraction < 1:
        train = train.sample(frac=cfg.tuning.sample_fraction, random_state=cfg.random_state)
    enc = FeatureEncoder(cfg.features.categorical, cfg.features.active_numerical).fit(train)
    target = cfg.target.column

    print(f"  tuning: {cfg.tuning.n_trials} trials on {len(train):,} rows ...", flush=True)

    def on_trial(i: int, params: dict[str, Any], score: float) -> None:
        mlflow.log_metric("tuning_macro_f1", score, step=i)
        print(
            f"    trial {i + 1}/{cfg.tuning.n_trials}: macro_f1={score:.4f} "
            f"n_estimators={params['n_estimators']}",
            flush=True,
        )

    result = random_search(
        cfg.model,
        cfg.tuning,
        enc.transform(train),
        train[target],
        enc.transform(valid),
        valid[target],
        cfg.random_state,
        on_trial=on_trial,
    )
    result.to_yaml(
        path,
        metadata={
            "variant": cfg.variant,
            "tune_train": f"{splits.tune_train[0]}-{splits.tune_train[-1]}",
            "tune_valid": f"{splits.tune_valid[0]}-{splits.tune_valid[-1]}",
            "n_trials": cfg.tuning.n_trials,
            "sample_fraction": cfg.tuning.sample_fraction,
            "config_hash": cfg.config_hash(),
            "git_commit": git_commit(),
        },
    )
    mlflow.log_text(pd.DataFrame(result.trials).to_csv(index=False), "tuning/trials.csv")


def run_static_baseline(
    cfg: ExperimentConfig, df: pd.DataFrame, *, retune: bool = False
) -> StaticBaselineResult:
    """Run the static baseline on a gold-table frame and log everything to MLflow."""
    import mlflow

    if cfg.strategy.name != "static":
        raise ValueError("run_static_baseline requires strategy.name == 'static'")
    splits = static_splits(cfg)
    tuned_path = cfg.paths.tuned_params_dir / f"{cfg.variant}.yaml"
    setup_mlflow(cfg.paths.mlruns, cfg.experiment_name)

    with mlflow.start_run(run_name=cfg.run_name or f"static_{cfg.variant}") as run:
        mlflow.log_params(
            {
                "strategy": "static",
                "model_type": cfg.model.type,
                "use_epc": cfg.features.use_epc,
                "random_state": cfg.random_state,
                "sample_fraction": cfg.sample_fraction or 1.0,
                "config_hash": cfg.config_hash(),
                "git_commit": git_commit(),
                "train_quarters": f"{splits.final_train[0]}-{splits.final_train[-1]}",
                "eval_quarters": f"{splits.evaluation[0]}-{splits.evaluation[-1]}",
                "n_features": len(cfg.features.all),
            }
        )
        mlflow.log_dict(cfg.model_dump(mode="json"), "config.json")

        tuned_now = retune or not tuned_path.exists()
        if not tuned_now:
            print(f"  using frozen hyperparameters from {tuned_path}", flush=True)
        if tuned_now:
            _tune(cfg, df, splits, tuned_path)
        params = load_tuned_params(tuned_path)
        mlflow.log_params({f"hp_{k}": v for k, v in params.items()})
        mlflow.log_param("tuned_in_this_run", tuned_now)
        mlflow.log_artifact(str(tuned_path), "tuning")

        # f1_ref: frozen params, trained on tune-train quarters, scored on 2019
        print("  fitting f1_ref model (tune-train quarters) ...", flush=True)
        tune_train = df[df[QUARTER_COLUMN].isin(splits.tune_train)]
        ref_est, ref_enc = _fit(cfg, params, tune_train)
        reference = _score(cfg, ref_est, ref_enc, df, splits.tune_valid)
        f1_ref = float(reference["macro_f1"].mean())
        threshold = quality_threshold(f1_ref, cfg.evaluation.tolerance)

        # deployed static model: whole baseline period, never retrained
        print("  fitting final static model (whole baseline period) ...", flush=True)
        final_train = df[df[QUARTER_COLUMN].isin(splits.final_train)]
        est, enc = _fit(cfg, params, final_train)
        quarterly = _score(cfg, est, enc, df, splits.evaluation)

        rec = recovery_time(quarterly["macro_f1"].tolist(), threshold)
        loss = cumulative_loss(quarterly["macro_f1"].tolist(), f1_ref)

        for step, row in enumerate(quarterly.itertuples(index=False)):
            mlflow.log_metric("macro_f1", row.macro_f1, step=step)
            mlflow.log_metric("accuracy", row.accuracy, step=step)
            mlflow.log_metric("retrained", 0, step=step)
        summary = {
            "f1_ref": f1_ref,
            "quality_threshold": threshold,
            "cumulative_loss": loss,
            "retraining_count": 0,
            "degraded": int(rec.degraded),
            "recovered": int(rec.recovered),
            "min_macro_f1": float(quarterly["macro_f1"].min()),
        }
        if not math.isnan(rec.recovery_time):
            summary["recovery_time"] = rec.recovery_time
        mlflow.log_metrics(summary)

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            reference.assign(split="f1_ref").to_csv(t / "reference_quarters.csv", index=False)
            quarterly.assign(split="evaluation").to_csv(t / "evaluation_quarters.csv", index=False)
            plot_f1_curve(
                quarterly, f1_ref, threshold, f"Static {cfg.variant}", t / "macro_f1_curve.png"
            )
            (t / "feature_encoder.json").write_text(
                json.dumps({"columns": enc.columns, "categories": enc.categories}, indent=2)
            )
            (t / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
            save_estimator(est, cfg.model.type, t / "model")
            mlflow.log_artifacts(str(t))

        return StaticBaselineResult(
            params=params,
            f1_ref=f1_ref,
            threshold=threshold,
            reference=reference,
            quarterly=quarterly,
            recovery=rec,
            cumulative_loss=loss,
            run_id=run.info.run_id,
        )
