from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from gc_mbo.fifo_horizon import load_fifo_horizon


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
OUT = ROOT / "artifacts" / "reports" / "attempt_ev_l2_v4"
RUST_MANIFEST = ROOT / "rust" / "gc-mbo" / "Cargo.toml"
MONTHS = [202510, 202511, 202512, 202601, 202602, 202603, 202604, 202605, 202606, 202607]
LATENCIES_MS = [50, 100, 250, 500]
TTL_NS = 500_000_000


def event_path(month: int) -> Path:
    matches = sorted(FEATURES.glob(f"*{month:06d}*.events.bin.zst"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one normalized event file for {month}, found {matches}")
    return matches[0]


def build_candidates(month: int) -> tuple[Path, dict[str, object]]:
    labels, _, _ = load_fifo_horizon(
        FEATURES / f"fifo_horizon_conservative_{month}.labels.bin.zst"
    )
    records: list[pd.DataFrame] = []
    counts: dict[str, int] = {}
    candidate_id = 0
    for latency_ms in LATENCIES_MS:
        rows = labels[labels["latency_ms"] == latency_ms]
        cancel_ack = rows["arrival_ts"] + TTL_NS + latency_ms * 1_000_000
        for side, fill_field, entry_field in (
            (1, "bid_fill_ts", "bid_price_px"),
            (-1, "ask_fill_ts", "ask_price_px"),
        ):
            mask = (
                (rows["entry_valid"] == 1)
                & (rows[fill_field] > 0)
                & (rows[fill_field] <= cancel_ack)
            )
            index = np.flatnonzero(mask)
            size = len(index)
            records.append(
                pd.DataFrame(
                    {
                        "candidate_id": np.arange(candidate_id, candidate_id + size, dtype=np.uint64),
                        "month": month,
                        "latency_ms": latency_ms,
                        "sample_index": rows["sample_index"][index],
                        "arrival_ts": rows["arrival_ts"][index],
                        "cancel_ack_ts": cancel_ack[index],
                        "fill_ts": rows[fill_field][index],
                        "side": side,
                        "entry_raw": rows[entry_field][index],
                        "instrument_id": rows["instrument_id"][index],
                    }
                )
            )
            candidate_id += size
            counts[f"L{latency_ms}_{'long' if side > 0 else 'short'}"] = size
    frame = pd.concat(records, ignore_index=True).sort_values(
        ["fill_ts", "candidate_id"], kind="stable"
    )
    if frame.candidate_id.duplicated().any():
        raise RuntimeError("duplicate candidate_id")
    path = OUT / f"attempt_target_candidates_{month}.csv"
    frame.to_csv(path, index=False)
    audit = {
        "month": month,
        "candidates": int(len(frame)),
        "counts": counts,
        "ttl_ns": TTL_NS,
        "latencies_ms": LATENCIES_MS,
        "all_fills_before_cancel_ack": bool((frame.fill_ts <= frame.cancel_ack_ts).all()),
        "all_entries_nonzero": bool((frame.entry_raw > 0).all()),
    }
    return path, audit


def run_replay(month: int, candidates: Path) -> dict[str, object]:
    output = OUT / f"attempt_targets_{month}.csv"
    audit_path = OUT / f"attempt_targets_{month}.audit.json"
    command = [
        "cargo",
        "run",
        "--release",
        "--manifest-path",
        str(RUST_MANIFEST),
        "--bin",
        "attempt_targets",
        "--",
        "--input",
        str(event_path(month)),
        "--candidates",
        str(candidates),
        "--output",
        str(output),
        "--audit",
        str(audit_path),
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit["implementation_pass"]:
        raise RuntimeError(f"replay failed for {month}: {audit}")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", type=int, action="append")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    months = args.month or MONTHS
    OUT.mkdir(parents=True, exist_ok=True)
    audits: dict[str, object] = {}
    for month in months:
        candidates, build_audit = build_candidates(month)
        output = OUT / f"attempt_targets_{month}.csv"
        audit_path = OUT / f"attempt_targets_{month}.audit.json"
        if args.skip_existing and output.exists() and audit_path.exists():
            replay_audit = json.loads(audit_path.read_text(encoding="utf-8"))
        else:
            replay_audit = run_replay(month, candidates)
        audits[str(month)] = {"candidate_build": build_audit, "event_replay": replay_audit}
        print(
            f"{month}: {build_audit['candidates']:,} fills -> "
            f"{replay_audit['completed_target_rows']:,} action targets",
            flush=True,
        )
    (OUT / "attempt_target_replay_summary.json").write_text(
        json.dumps(audits, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
