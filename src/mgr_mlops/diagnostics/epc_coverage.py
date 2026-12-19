"""EPC coverage diagnostic for the static baseline.

Question: does the EPC model's drop below the quality threshold in 2023Q3-Q4 come from the
market, or from the falling share of transactions with a linked EPC (85% in 2023Q4)?
Method: score the saved static model per quarter separately on transactions with and
without EPC. If the with-EPC score holds while the overall score falls, the drop is a
coverage artefact; if the with-EPC score falls too, it is market drift.

Usage::

    python -m mgr_mlops.diagnostics.epc_coverage --config configs/static_xgb_epc.yaml
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from mgr_mlops.config import ExperimentConfig, load_config
from mgr_mlops.data.loader import QUARTER_COLUMN, load_gold
from mgr_mlops.data.quarters import quarter_range
from mgr_mlops.evaluation.subgroups import evaluate_by_flag
from mgr_mlops.modeling.models import load_estimator
from mgr_mlops.modeling.preprocessing import FeatureEncoder
from mgr_mlops.tracking import git_commit, setup_mlflow

FLAG = "has_epc"


def _latest_run_id(cfg: ExperimentConfig) -> str:
    import mlflow

    name = cfg.run_name or f"static_{cfg.variant}"
    runs = mlflow.search_runs(
        experiment_names=[cfg.experiment_name],
        filter_string=f"tags.mlflow.runName = '{name}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        raise SystemExit(f"No finished run '{name}' in experiment '{cfg.experiment_name}'")
    return str(runs.iloc[0]["run_id"])


def main(argv: list[str] | None = None) -> int:
    """Run the diagnostic and log it as its own MLflow run."""
    import mlflow

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id", help="Static-baseline run to diagnose (default: latest).")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if not cfg.features.use_epc:
        raise SystemExit("The diagnostic needs a config with features.use_epc = true")
    setup_mlflow(cfg.paths.mlruns, cfg.experiment_name)
    run_id = args.run_id or _latest_run_id(cfg)
    print(f"[epc_coverage] diagnosing run {run_id}", flush=True)

    model_dir = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="model"))
    enc_path = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="feature_encoder.json"
    )
    encoder = FeatureEncoder.from_json(json.loads(Path(enc_path).read_text()))
    model_file = next(p for p in model_dir.iterdir() if p.name.startswith("model."))
    estimator = load_estimator(cfg.model.type, model_file)

    quarters = quarter_range(cfg.periods.eval_start, cfg.periods.eval_end)
    df = load_gold(
        cfg.paths.warehouse,
        cfg.paths.gold_table,
        [*encoder.columns, cfg.target.column, FLAG],
        quarters[0],
        quarters[-1],
        cfg.sample_fraction,
    )
    print(f"  {len(df):,} rows", flush=True)

    table = evaluate_by_flag(
        estimator.predict,
        encoder.transform(df),
        df[cfg.target.column],
        df[QUARTER_COLUMN],
        df[FLAG],
        quarters,
        cfg.target.n_classes,
        flag_name="epc",
    )
    cols = ["quarter", "epc_share", "macro_f1_all", "macro_f1_with_epc", "macro_f1_without_epc"]
    print(table[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)

    with mlflow.start_run(run_name=f"diagnostic_epc_coverage_{cfg.variant}"):
        mlflow.set_tags({"diagnostic": "epc_coverage", "source_run_id": run_id})
        mlflow.log_params({"model_type": cfg.model.type, "git_commit": git_commit()})
        for step, row in enumerate(table.itertuples(index=False)):
            for key in ("epc_share", "macro_f1_all", "macro_f1_with_epc", "macro_f1_without_epc"):
                value = getattr(row, key)
                if value == value:  # skip NaN (empty subgroup)
                    mlflow.log_metric(key, value, step=step)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "epc_coverage_by_quarter.csv"
            table.to_csv(out, index=False)
            mlflow.log_artifact(str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
