from pathlib import Path

import pytest
from pydantic import ValidationError

from mgr_mlops.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize(
    "name",
    [
        "base.yaml",
        "smoke_test.yaml",
        "static_xgb_epc.yaml",
        "static_xgb_no_epc.yaml",
        "static_lgbm_epc.yaml",
        "static_lgbm_no_epc.yaml",
    ],
)
def test_configs_are_valid(name: str) -> None:
    cfg = load_config(CONFIGS / name)
    assert cfg.random_state == 42


def test_smoke_inherits_and_overrides() -> None:
    cfg = load_config(CONFIGS / "smoke_test.yaml")
    assert cfg.experiment_name == "smoke_test"
    assert cfg.periods.eval_end == "2020Q4"
    assert cfg.periods.base_start == "2015Q1"
    assert cfg.tuning.n_trials == 2
    assert cfg.tuning.search_space["xgboost"]["max_depth"].integer


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(f"extends: {CONFIGS / 'base.yaml'}\ntypo_key: 1\n")
    with pytest.raises(ValidationError):
        load_config(bad)


def test_leaky_feature_in_config_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        f"extends: {CONFIGS / 'base.yaml'}\nfeatures:\n  categorical: [property_type, price]\n"
    )
    with pytest.raises(ValidationError, match="Forbidden"):
        load_config(bad)


def test_f1_ref_quarters_follow_tune_train_end() -> None:
    cfg = load_config(CONFIGS / "base.yaml")
    assert cfg.f1_ref_quarters == ["2019Q1", "2019Q2", "2019Q3", "2019Q4"]


def test_unordered_periods_are_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(f"extends: {CONFIGS / 'base.yaml'}\nperiods:\n  tune_train_end: '2020Q2'\n")
    with pytest.raises(ValidationError):
        load_config(bad)


def test_missing_search_space_for_model_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        f"extends: {CONFIGS / 'base.yaml'}\nmodel:\n  type: lightgbm\n"
        "tuning:\n  search_space:\n    lightgbm: null\n"
    )
    with pytest.raises(ValidationError):
        load_config(bad)
