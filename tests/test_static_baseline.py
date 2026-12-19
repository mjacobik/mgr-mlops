"""End-to-end run of the static baseline on synthetic data (needs mlflow + the model library)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mgr_mlops.config import load_config
from mgr_mlops.data.quarters import quarter_range

pytest.importorskip("mlflow")

from mgr_mlops.simulation.static_baseline import run_static_baseline  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _synthetic(cfg, n_per_quarter: int = 150) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frames = []
    for q in quarter_range("2015Q1", "2020Q4"):
        n = n_per_quarter
        d = {"transaction_quarter": [q] * n}
        for c in cfg.features.categorical:
            d[c] = rng.choice(["A", "B", "C"], n)
        for c in cfg.features.active_numerical:
            d[c] = rng.normal(size=n)
        signal = d["imd_score"] + (0.0 if q < "2020Q1" else 1.5) * d["latitude"]
        d[cfg.target.column] = np.digitize(signal, np.quantile(signal, [1 / 3, 2 / 3]))
        frames.append(pd.DataFrame(d))
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("model_type", ["xgboost", "lightgbm"])
def test_static_baseline_end_to_end(tmp_path: Path, model_type: str) -> None:
    pytest.importorskip(model_type)
    cfg = load_config(CONFIGS / "smoke_test.yaml")
    cfg = cfg.model_copy(
        update={
            "model": cfg.model.model_copy(update={"type": model_type}),
            "paths": cfg.paths.model_copy(
                update={"mlruns": tmp_path / "mlruns", "tuned_params_dir": tmp_path / "tuned"}
            ),
        }
    )
    assert cfg.variant == f"{model_type}_epc"
    df = _synthetic(cfg)

    res = run_static_baseline(cfg, df)
    tuned = tmp_path / "tuned" / f"{cfg.variant}.yaml"
    assert tuned.exists()
    assert res.quarterly["quarter"].tolist() == ["2020Q1", "2020Q2", "2020Q3", "2020Q4"]
    assert 0 < res.f1_ref <= 1
    assert res.threshold == pytest.approx(0.95 * res.f1_ref)

    # Second run must reuse the frozen parameters, not tune again.
    mtime = tuned.stat().st_mtime_ns
    res2 = run_static_baseline(cfg, df)
    assert tuned.stat().st_mtime_ns == mtime
    assert res2.params == res.params
