import pytest

from mgr_mlops.data.quarters import from_index, quarter_range, shift, to_index, validate_quarter


def test_roundtrip_and_shift() -> None:
    assert from_index(to_index("2019Q4")) == "2019Q4"
    assert shift("2019Q4", 1) == "2020Q1"
    assert shift("2020Q1", -1) == "2019Q4"


def test_range_is_inclusive_and_ordered() -> None:
    r = quarter_range("2018Q3", "2019Q2")
    assert r == ["2018Q3", "2018Q4", "2019Q1", "2019Q2"]
    assert r == sorted(r)


@pytest.mark.parametrize("bad", ["2019Q5", "2019-Q1", "19Q1", "2019q1"])
def test_invalid_quarters(bad: str) -> None:
    with pytest.raises(ValueError):
        validate_quarter(bad)
