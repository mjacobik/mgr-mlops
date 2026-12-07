"""Temporal splits. Every split is a list of whole quarters; nothing is shuffled across time."""

from __future__ import annotations

from dataclasses import dataclass

from mgr_mlops.config import ExperimentConfig
from mgr_mlops.data.quarters import quarter_range, shift


@dataclass(frozen=True)
class StaticSplits:
    """Quarters used by the static baseline (strategy ``static``)."""

    tune_train: list[str]  # hyperparameter search + f1_ref model training
    tune_valid: list[str]  # validation quarters = f1_ref quarters
    final_train: list[str]  # the deployed static model (whole baseline period)
    evaluation: list[str]  # shock period, no retraining


def static_splits(cfg: ExperimentConfig) -> StaticSplits:
    """Build the static-baseline splits and check they respect temporal order."""
    p = cfg.periods
    splits = StaticSplits(
        tune_train=quarter_range(p.base_start, p.tune_train_end),
        tune_valid=quarter_range(shift(p.tune_train_end, 1), p.base_end),
        final_train=quarter_range(p.base_start, p.base_end),
        evaluation=quarter_range(p.eval_start, p.eval_end),
    )
    assert max(splits.tune_train) < min(splits.tune_valid)
    assert max(splits.final_train) < min(splits.evaluation)
    assert splits.tune_valid == cfg.f1_ref_quarters
    return splits
