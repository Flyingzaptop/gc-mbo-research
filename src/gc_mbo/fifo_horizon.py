from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import zstandard as zstd


MAGIC = b"GCFIFO1\0"
VERSION = 2
HORIZON_COUNT = 14
SCENARIO_COUNT = 6
HEADER_FIXED = struct.Struct("<8sIIII")
LATENCIES = struct.Struct(f"<{SCENARIO_COUNT}I")
HORIZONS = struct.Struct(f"<{HORIZON_COUNT}Q")

FIFO_DTYPE = np.dtype(
    [
        ("sample_index", "<u4"),
        ("latency_ms", "<u4"),
        ("signal_ts", "<u8"),
        ("arrival_ts", "<u8"),
        ("entry_bid_px", "<i8"),
        ("entry_ask_px", "<i8"),
        ("bid_price_px", "<i8"),
        ("ask_price_px", "<i8"),
        ("bid_ahead_qty", "<u4"),
        ("ask_ahead_qty", "<u4"),
        ("bid_ahead_orders", "<u4"),
        ("ask_ahead_orders", "<u4"),
        ("bid_fill_ts", "<u8"),
        ("ask_fill_ts", "<u8"),
        ("invalidation_ts", "<u8"),
        ("target_valid_mask", "<u2"),
        ("bid_markout_valid_mask", "<u2"),
        ("ask_markout_valid_mask", "<u2"),
        ("entry_valid", "u1"),
        ("_padding", "V1"),
        ("instrument_id", "<u4"),
        ("book_generation", "<u4"),
        ("target_bid_px", "<i8", (HORIZON_COUNT,)),
        ("target_ask_px", "<i8", (HORIZON_COUNT,)),
        ("bid_markout_bid_px", "<i8", (HORIZON_COUNT,)),
        ("bid_markout_ask_px", "<i8", (HORIZON_COUNT,)),
        ("ask_markout_bid_px", "<i8", (HORIZON_COUNT,)),
        ("ask_markout_ask_px", "<i8", (HORIZON_COUNT,)),
    ]
)


def load_fifo_horizon(path: Path | str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load FIFO/taker horizon labels and their embedded scenario definition."""

    with zstd.open(Path(path), "rb") as reader:
        fixed = reader.read(HEADER_FIXED.size)
        if len(fixed) != HEADER_FIXED.size:
            raise ValueError(f"truncated FIFO header in {path}")
        magic, row_size, version, horizon_count, scenario_count = HEADER_FIXED.unpack(fixed)
        if (
            magic != MAGIC
            or row_size != FIFO_DTYPE.itemsize
            or version != VERSION
            or horizon_count != HORIZON_COUNT
            or scenario_count != SCENARIO_COUNT
        ):
            raise ValueError(
                f"bad FIFO header in {path}: "
                f"{magic!r}/{row_size}/{version}/{horizon_count}/{scenario_count}"
            )
        latency_bytes = reader.read(LATENCIES.size)
        horizon_bytes = reader.read(HORIZONS.size)
        if len(latency_bytes) != LATENCIES.size or len(horizon_bytes) != HORIZONS.size:
            raise ValueError(f"truncated FIFO scenario header in {path}")
        latencies_ms = np.asarray(LATENCIES.unpack(latency_bytes), dtype=np.uint32)
        horizons_ns = np.asarray(HORIZONS.unpack(horizon_bytes), dtype=np.uint64)
        payload = reader.read()
    if len(payload) % FIFO_DTYPE.itemsize:
        raise ValueError(f"trailing FIFO bytes in {path}")
    return np.frombuffer(payload, dtype=FIFO_DTYPE).copy(), latencies_ms, horizons_ns
