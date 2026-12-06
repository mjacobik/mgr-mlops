"""Cross-layer contracts between dbt and the Python pipeline."""

from pathlib import Path

import pytest
import yaml

from mgr_mlops.config import load_config
from mgr_mlops.features import assert_no_forbidden_features, forbidden_matches

ROOT = Path(__file__).resolve().parents[1]


def test_n_classes_matches_dbt_var() -> None:
    dbt_vars = yaml.safe_load((ROOT / "dbt_project" / "dbt_project.yml").read_text())["vars"]
    cfg = load_config(ROOT / "configs" / "base.yaml")
    assert cfg.target.n_classes == dbt_vars["n_price_segments"]


@pytest.mark.parametrize(
    "col",
    [
        "price",
        "priceper",
        "transaction_quarter",
        "transaction_id",
        "normalized_postcode",
        "ruc21cd",
        "lsoa21cd",
        "lad25cd",
        "lsoa11cd",
        "price_segment",
        "lad_code",
        "imd25ind",
        "ashe_lad_year_key",
        "epc_lmk_key",
    ],
)
def test_leaky_columns_are_forbidden(col: str) -> None:
    assert col in forbidden_matches([col])


def test_configured_features_are_clean() -> None:
    cfg = load_config(ROOT / "configs" / "base.yaml")
    assert_no_forbidden_features(cfg.features.all)
    assert cfg.target.column not in cfg.features.all


def test_epc_toggle() -> None:
    cfg = load_config(ROOT / "configs" / "base.yaml")
    assert "epc_floor_area_m2" in cfg.features.all
    no_epc = cfg.features.model_copy(update={"use_epc": False})
    assert not any(c.startswith("epc_") for c in no_epc.all)


def test_gold_model_exposes_all_configured_features() -> None:
    sql = (ROOT / "dbt_project" / "models" / "gold" / "gold_ml_transactions.sql").read_text()
    cfg = load_config(ROOT / "configs" / "base.yaml")
    missing = [c for c in [*cfg.features.all, cfg.target.column] if c not in sql]
    assert not missing, f"Configured columns absent from gold_ml_transactions: {missing}"
