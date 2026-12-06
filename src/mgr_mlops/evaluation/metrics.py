"""Thesis metrics — definitions are fixed by AGENTS.md §3."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


def quality_threshold(f1_ref: float, tolerance: float) -> float:
    """Return ``(1 - tolerance) * f1_ref``."""
    return (1.0 - tolerance) * f1_ref


def cumulative_loss(f1_series: Sequence[float], f1_ref: float) -> float:
    """Sum of ``max(0, f1_ref - f1_t)`` over the evaluation quarters."""
    return float(sum(max(0.0, f1_ref - f1) for f1 in f1_series))


@dataclass(frozen=True)
class Recovery:
    """Result of the recovery-time computation."""

    recovery_time: float  # quarters; NaN if never recovered or never degraded
    degraded: bool
    recovered: bool


def recovery_time(f1_series: Sequence[float], threshold: float) -> Recovery:
    """Quarters from the first sub-threshold quarter to the next quarter at/above threshold.

    Parameters
    ----------
    f1_series
        Macro F1 per evaluation quarter, in chronological order.
    threshold
        Quality threshold, see :func:`quality_threshold`.
    """
    first_drop = next((i for i, f1 in enumerate(f1_series) if f1 < threshold), None)
    if first_drop is None:
        return Recovery(recovery_time=math.nan, degraded=False, recovered=True)
    back = next(
        (i for i in range(first_drop + 1, len(f1_series)) if f1_series[i] >= threshold), None
    )
    if back is None:
        return Recovery(recovery_time=math.nan, degraded=True, recovered=False)
    return Recovery(recovery_time=float(back - first_drop), degraded=True, recovered=True)
