import numpy as np

from mgr_mlops.config import ParamRange
from mgr_mlops.modeling.tuning import sample_params

SPACE = {
    "max_depth": ParamRange(low=4, high=10, integer=True),
    "learning_rate": ParamRange(low=0.02, high=0.3, log=True),
    "subsample": ParamRange(low=0.6, high=1.0),
}


def test_samples_respect_bounds_and_types() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = sample_params(SPACE, rng)
        assert isinstance(p["max_depth"], int) and 4 <= p["max_depth"] <= 10
        assert 0.02 <= p["learning_rate"] <= 0.3
        assert 0.6 <= p["subsample"] <= 1.0


def test_sampling_is_deterministic() -> None:
    a = sample_params(SPACE, np.random.default_rng(42))
    b = sample_params(SPACE, np.random.default_rng(42))
    assert a == b
