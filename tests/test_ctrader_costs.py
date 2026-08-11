import numpy as np
import pytest

from gc_mbo.ctrader_costs import usd_per_million_round_trip_commission


def test_usd_per_million_commission_scalar() -> None:
    result = usd_per_million_round_trip_commission(4250.0, 4251.0)
    assert result == pytest.approx(0.212525)


def test_usd_per_million_commission_vector_and_position_size() -> None:
    result = usd_per_million_round_trip_commission(
        np.array([4000.0, 4100.0]),
        np.array([4001.0, 4099.0]),
        quantity_units=2.0,
        rate_usd_per_million=30.0,
    )
    np.testing.assert_allclose(result, [0.48006, 0.49194])


def test_usd_per_million_commission_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="quantity_units"):
        usd_per_million_round_trip_commission(1.0, 1.0, quantity_units=0)
    with pytest.raises(ValueError, match="prices"):
        usd_per_million_round_trip_commission(-1.0, 1.0)
