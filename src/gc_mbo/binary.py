from __future__ import annotations

import shutil
import struct
from pathlib import Path
from typing import Iterator

import numpy as np
import zstandard as zstd

HEADER_SIZE = 16
MAGIC_EVENT = b"GCMBOE1\0"
MAGIC_CADENCE = b"GCMBOC1\0"

EVENT_DTYPE = np.dtype(
    [
        ("effective_ts", "<u8"),
        ("ts_event", "<u8"),
        ("ts_recv", "<u8"),
        ("symbol", "<u8"),
        ("order_id", "<u8"),
        ("price", "<i8"),
        ("bid_px", "<i8"),
        ("ask_px", "<i8"),
        ("session_notional", "<f8"),
        ("session_volume", "<u8"),
        ("instrument_id", "<u4"),
        ("size", "<u4"),
        ("sequence", "<u4"),
        ("ts_in_delta", "<i4"),
        ("bid_size", "<u4"),
        ("ask_size", "<u4"),
        ("bid_count", "<u4"),
        ("ask_count", "<u4"),
        ("anomaly_count", "<u4"),
        ("flags", "u1"),
        ("action", "u1"),
        ("side", "u1"),
        ("channel_id", "u1"),
        ("book_valid", "u1"),
        ("is_snapshot", "u1"),
        ("_pad0", "u1"),
        ("_pad1", "u1"),
    ]
)

CADENCE_DTYPE = np.dtype(
    [
        ("ts", "<u8"),
        ("symbol", "<u8"),
        ("event_end_idx", "<u8"),
        ("bid_px", "<i8"),
        ("ask_px", "<i8"),
        ("session_notional", "<f8"),
        ("session_volume", "<u8"),
        ("instrument_id", "<u4"),
        ("anomaly_count", "<u4"),
        ("bid_size_1", "<u4"),
        ("ask_size_1", "<u4"),
        ("bid_count_1", "<u4"),
        ("ask_count_1", "<u4"),
        ("bid_size_5", "<u4"),
        ("ask_size_5", "<u4"),
        ("bid_count_5", "<u4"),
        ("ask_count_5", "<u4"),
        ("bid_size_10", "<u4"),
        ("ask_size_10", "<u4"),
        ("bid_count_10", "<u4"),
        ("ask_count_10", "<u4"),
        ("add_bid", "<u8"),
        ("add_ask", "<u8"),
        ("cancel_bid", "<u8"),
        ("cancel_ask", "<u8"),
        ("modify_bid_delta", "<i8"),
        ("modify_ask_delta", "<i8"),
        ("trade_buy", "<u8"),
        ("trade_sell", "<u8"),
        ("trade_notional", "<f8"),
        ("count_add", "<u4"),
        ("count_cancel", "<u4"),
        ("count_modify", "<u4"),
        ("count_trade", "<u4"),
        ("count_fill", "<u4"),
        ("count_all", "<u4"),
        ("book_valid", "u1"),
        ("_pad", "u1", 7),
    ]
)

assert EVENT_DTYPE.itemsize == 124
assert CADENCE_DTYPE.itemsize == 216


def _read_header(reader, expected_magic: bytes, expected_size: int) -> None:
    header = reader.read(HEADER_SIZE)
    if len(header) != HEADER_SIZE:
        raise ValueError("Truncated feature file header")
    magic, row_size, version = struct.unpack("<8sII", header)
    if magic != expected_magic or row_size != expected_size or version != 1:
        raise ValueError(
            f"Bad feature header: magic={magic!r}, row_size={row_size}, version={version}"
        )


def iter_zstd_records(
    path: Path | str,
    dtype: np.dtype,
    magic: bytes,
    rows_per_chunk: int = 1_000_000,
) -> Iterator[np.ndarray]:
    chunk_bytes = rows_per_chunk * dtype.itemsize
    with zstd.open(Path(path), "rb") as reader:
        _read_header(reader, magic, dtype.itemsize)
        carry = b""
        while True:
            block = reader.read(chunk_bytes)
            if not block:
                break
            block = carry + block
            full = len(block) // dtype.itemsize * dtype.itemsize
            if full:
                yield np.frombuffer(block[:full], dtype=dtype).copy()
            carry = block[full:]
        if carry:
            raise ValueError(f"Trailing {len(carry)} bytes in {path}")


def load_cadence(path: Path | str) -> np.ndarray:
    chunks = list(iter_zstd_records(path, CADENCE_DTYPE, MAGIC_CADENCE))
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=CADENCE_DTYPE)


def decompress_events(path: Path | str, cache_path: Path | str) -> Path:
    src = Path(path)
    dst = Path(cache_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size >= HEADER_SIZE:
        payload = dst.stat().st_size - HEADER_SIZE
        if payload % EVENT_DTYPE.itemsize == 0:
            with dst.open("rb") as reader:
                _read_header(reader, MAGIC_EVENT, EVENT_DTYPE.itemsize)
            return dst
    tmp = dst.with_suffix(dst.suffix + ".partial")
    with zstd.open(src, "rb") as reader, tmp.open("wb") as writer:
        shutil.copyfileobj(reader, writer, length=16 * 1024 * 1024)
    with tmp.open("rb") as reader:
        _read_header(reader, MAGIC_EVENT, EVENT_DTYPE.itemsize)
    if (tmp.stat().st_size - HEADER_SIZE) % EVENT_DTYPE.itemsize:
        raise ValueError(f"Invalid event payload size in {tmp}")
    tmp.replace(dst)
    return dst


def mmap_events(path: Path | str) -> np.memmap:
    path = Path(path)
    with path.open("rb") as reader:
        _read_header(reader, MAGIC_EVENT, EVENT_DTYPE.itemsize)
    count = (path.stat().st_size - HEADER_SIZE) // EVENT_DTYPE.itemsize
    return np.memmap(path, dtype=EVENT_DTYPE, mode="r", offset=HEADER_SIZE, shape=(count,))


def unpack_symbol(code: int) -> str:
    return int(code).to_bytes(8, "little").split(b"\0", 1)[0].decode("ascii")

