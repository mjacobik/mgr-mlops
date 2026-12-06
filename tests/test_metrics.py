import math

from mgr_mlops.evaluation.metrics import cumulative_loss, quality_threshold, recovery_time


def test_quality_threshold() -> None:
    assert quality_threshold(0.8, 0.05) == 0.8 * 0.95


def test_cumulative_loss_ignores_gains() -> None:
    assert math.isclose(cumulative_loss([0.7, 0.9, 0.6], f1_ref=0.8), 0.3)


def test_recovery_time_basic() -> None:
    r = recovery_time([0.80, 0.60, 0.65, 0.79], threshold=0.76)
    assert r.degraded and r.recovered and r.recovery_time == 2


def test_recovery_time_never_recovers() -> None:
    r = recovery_time([0.6, 0.6], threshold=0.76)
    assert r.degraded and not r.recovered and math.isnan(r.recovery_time)


def test_recovery_time_never_degrades() -> None:
    r = recovery_time([0.8, 0.9], threshold=0.76)
    assert not r.degraded and math.isnan(r.recovery_time)
