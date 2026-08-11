from __future__ import annotations

import numpy as np


def usd_per_million_round_trip_commission(
    entry_price,
    exit_price,
    *,
    quantity_units: float = 1.0,
    rate_usd_per_million: float = 25.0,
):
    """Commission on both execution legs for USD-quoted instruments."""
    if quantity_units <= 0:
        raise ValueError("quantity_units must be positive")
    if rate_usd_per_million < 0:
        raise ValueError("rate_usd_per_million cannot be negative")
    entry = np.asarray(entry_price, dtype=np.float64)
    exit_ = np.asarray(exit_price, dtype=np.float64)
    if np.any(entry < 0) or np.any(exit_ < 0):
        raise ValueError("execution prices cannot be negative")
    result = (
        (entry + exit_)
        * float(quantity_units)
        * float(rate_usd_per_million)
        / 1_000_000.0
    )
    return float(result) if result.ndim == 0 else result
