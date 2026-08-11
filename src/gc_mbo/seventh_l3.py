from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import zstandard as zstd

MAGIC = b"GCL3F1\0\0"
FEATURE_COUNT = 266
LOOKBACK_NS = 2_000_000_000


def load_l3(path: Path) -> np.ndarray:
    with zstd.open(path, "rb") as reader:
        header = reader.read(16)
        magic, row_size, version = struct.unpack("<8sII", header)
        if magic != MAGIC or row_size != FEATURE_COUNT * 4 or version != 1:
            raise ValueError(f"bad L3 header in {path}: {magic!r}/{row_size}/{version}")
        payload = reader.read()
    if len(payload) % row_size:
        raise ValueError(f"trailing L3 bytes in {path}")
    return np.frombuffer(payload, dtype="<f4").reshape(-1, FEATURE_COUNT).copy()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def orphan_quarantine(decision_ts: np.ndarray, audit: dict) -> np.ndarray:
    mask = np.zeros(len(decision_ts), dtype=bool)
    for row in audit["adjudication"]:
        if row["classification"] == "true_orphan":
            start = int(row["ts"])
            mask |= (decision_ts >= start) & (decision_ts <= start + LOOKBACK_NS)
    return mask


def emit_adjudication_and_context(root: Path, audits: dict[int, dict]) -> pd.DataFrame:
    reports = root / "artifacts/reports"
    context_dir = reports / "fill_anomaly_context"
    context_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for month, audit in audits.items():
        for row in audit["adjudication"]:
            item = dict(row)
            item["month"] = month
            item["same_event_t_order_ids"] = [int(x) for x in item["same_event_t_order_ids"]]
            rows.append(item)
        for number, context in enumerate(audit["fill_context"], 1):
            target = context_dir / f"{month}_{number:02d}_{context['order_id']}.json"
            target.write_text(json.dumps(context, indent=2) + "\n", encoding="utf-8")
    frame = pd.DataFrame(rows).sort_values(["month", "ts", "order_id"]).reset_index(drop=True)
    frame.to_parquet(reports / "fill_anomaly_adjudication.parquet", index=False)
    return frame
