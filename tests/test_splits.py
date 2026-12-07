"""Anti-leakage: the static baseline never trains on quarters it is evaluated on."""

from pathlib import Path

from mgr_mlops.config import load_config
from mgr_mlops.simulation.splits import static_splits

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_static_splits_are_disjoint_and_ordered() -> None:
    s = static_splits(load_config(CONFIGS / "static_xgb_epc.yaml"))
    assert s.tune_train[0] == "2015Q1" and s.tune_train[-1] == "2018Q4"
    assert s.tune_valid == ["2019Q1", "2019Q2", "2019Q3", "2019Q4"]
    assert s.final_train == [*s.tune_train, *s.tune_valid]
    assert s.evaluation[0] == "2020Q1" and s.evaluation[-1] == "2023Q4"
    assert not set(s.final_train) & set(s.evaluation)
    assert not set(s.tune_train) & set(s.tune_valid)
    assert max(s.final_train) < min(s.evaluation)
