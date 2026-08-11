from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import zstandard as zstd


ALIGNMENT_MAGIC = b"GCL3A1\0\0"
ALIGNMENT_DTYPE = np.dtype(
    [
        ("candidate_ts", "<u8"),
        ("event_ts", "<u8"),
        ("bid_px", "<i8"),
        ("ask_px", "<i8"),
    ]
)


def load_alignment(path: Path | str) -> np.ndarray:
    with zstd.open(Path(path), "rb") as reader:
        header = reader.read(16)
        magic, row_size, version = struct.unpack("<8sII", header)
        if magic != ALIGNMENT_MAGIC or row_size != ALIGNMENT_DTYPE.itemsize or version != 1:
            raise ValueError(f"bad L3 alignment header in {path}")
        payload = reader.read()
    if len(payload) % ALIGNMENT_DTYPE.itemsize:
        raise ValueError(f"trailing L3 alignment bytes in {path}")
    return np.frombuffer(payload, dtype=ALIGNMENT_DTYPE).copy()


def l3_feature_names() -> list[str]:
    names: list[str] = []
    age_stats = ("mean", "q25", "q50", "q75", "frac_gt_100ms", "frac_gt_1s", "frac_gt_5s")
    for side in ("bid", "ask"):
        for band in (1, 3, 5, 10):
            names.extend(f"{side}_age_l{band}_{stat}" for stat in age_stats)
    queue_stats = ("orders", "hhi", "front_fraction", "back_fraction", "front_age")
    for side in ("bid", "ask"):
        for level in (1, 2, 3):
            names.extend(f"{side}_queue_l{level}_{stat}" for stat in queue_stats)
    lifecycle_stats = (
        "add_age_lt100ms",
        "add_age_100ms_1s",
        "add_age_1s_5s",
        "add_age_ge5s",
        "cancel_age_lt100ms",
        "cancel_age_100ms_1s",
        "cancel_age_1s_5s",
        "cancel_age_ge5s",
        "fill_age_lt100ms",
        "fill_age_100ms_1s",
        "fill_age_1s_5s",
        "fill_age_ge5s",
        "priority_loss",
        "short_completed_fraction",
        "completed_age_q25",
        "completed_age_q50",
        "completed_age_q75",
        "cancel_front",
        "cancel_middle",
        "cancel_back",
    )
    for side in ("bid", "ask"):
        for window in ("100ms", "500ms", "2s"):
            names.extend(f"{side}_life_{window}_{stat}" for stat in lifecycle_stats)
    refill_stats = ("consumed_log", "restored_log", "ratio", "latency_ms", "unrestored_log")
    for side in ("bid", "ask"):
        for lag in ("10ms", "25ms", "50ms", "100ms", "250ms", "500ms"):
            names.extend(f"{side}_refill_{lag}_{stat}" for stat in refill_stats)
    if len(names) != 266:
        raise AssertionError(f"L3 name count {len(names)}")
    return names


def oriented_l3_summary(features: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, list[str]]:
    names = l3_feature_names()
    index = {name: number for number, name in enumerate(names)}
    direction = np.asarray(direction)
    long = direction > 0

    def oriented(field: str) -> tuple[np.ndarray, np.ndarray]:
        bid = features[:, index[f"bid_{field}"]]
        ask = features[:, index[f"ask_{field}"]]
        support = np.where(long, bid, ask)
        resistance = np.where(long, ask, bid)
        return support, resistance

    columns: list[np.ndarray] = []
    output_names: list[str] = []

    def add_pair(field: str, label: str) -> None:
        support, resistance = oriented(field)
        columns.extend((support, resistance, support - resistance))
        output_names.extend((f"support_{label}", f"resistance_{label}", f"support_minus_resistance_{label}"))

    add_pair("age_l1_q50", "age_l1_q50_s")
    add_pair("age_l3_q50", "age_l3_q50_s")
    add_pair("age_l1_frac_gt_1s", "persistent_l1")
    add_pair("queue_l1_hhi", "queue_l1_hhi")
    add_pair("queue_l1_front_age", "queue_l1_front_age_s")
    for window in ("100ms", "500ms", "2s"):
        add_pair(f"life_{window}_short_completed_fraction", f"ephemeral_{window}")
        add_pair(f"life_{window}_cancel_age_lt100ms", f"fast_cancel_log_{window}")
        add_pair(f"life_{window}_cancel_front", f"front_cancel_log_{window}")
    for lag in ("50ms", "100ms", "250ms", "500ms"):
        add_pair(f"refill_{lag}_ratio", f"refill_ratio_{lag}")
        add_pair(f"refill_{lag}_unrestored_log", f"unrestored_log_{lag}")
    return np.column_stack(columns).astype(np.float32), output_names

