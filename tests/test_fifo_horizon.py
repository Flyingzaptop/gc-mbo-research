from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import zstandard as zstd

from gc_mbo.fifo_horizon import (
    FIFO_DTYPE,
    HEADER_FIXED,
    HORIZON_COUNT,
    HORIZONS,
    LATENCIES,
    MAGIC,
    SCENARIO_COUNT,
    VERSION,
    load_fifo_horizon,
)


def test_fifo_dtype_matches_rust_row() -> None:
    assert FIFO_DTYPE.itemsize == 784
    assert FIFO_DTYPE.fields["target_bid_px"][1] == 112


def test_load_fifo_horizon_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "labels.bin.zst"
    rows = np.zeros(2, dtype=FIFO_DTYPE)
    rows[0]["sample_index"] = 7
    rows[0]["entry_valid"] = 1
    rows[0]["target_bid_px"][3] = 4_000_000_000_000
    latencies = (0, 50, 100, 250, 500, 1_000)
    horizons = tuple((index + 1) * 50_000_000 for index in range(HORIZON_COUNT))
    with path.open("wb") as output:
        with zstd.ZstdCompressor().stream_writer(output, closefd=False) as writer:
            writer.write(
                HEADER_FIXED.pack(
                    MAGIC,
                    FIFO_DTYPE.itemsize,
                    VERSION,
                    HORIZON_COUNT,
                    SCENARIO_COUNT,
                )
            )
            writer.write(LATENCIES.pack(*latencies))
            writer.write(HORIZONS.pack(*horizons))
            writer.write(rows.tobytes())
    loaded, loaded_latencies, loaded_horizons = load_fifo_horizon(path)
    assert np.array_equal(loaded, rows)
    assert loaded_latencies.tolist() == list(latencies)
    assert loaded_horizons.tolist() == list(horizons)
