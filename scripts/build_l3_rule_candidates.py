from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import zstandard as zstd

from gc_mbo.binary import load_cadence
from gc_mbo.rule_strategy import NS_SECOND, TICK_USD, build_rule_state, onset_direction
from gc_mbo.sixth_cache import CANDIDATE_DTYPE, CANDIDATE_MAGIC
from gc_mbo.usd_poc import month_from_path


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
TRAIN_MONTHS = tuple(range(202510, 202513)) + tuple(range(202601, 202606))
LATENCY_NS = 50_000_000


def refractory(direction: np.ndarray, seconds: int) -> np.ndarray:
    candidates = np.flatnonzero(direction != 0)
    output = np.zeros_like(direction, dtype=np.int8)
    last = -10**12
    for index in candidates:
        if int(index) >= last + seconds:
            output[index] = direction[index]
            last = int(index)
    return output


def candidate_signals(state) -> dict[str, np.ndarray]:
    sigma60 = np.maximum(state.vol60 * np.sqrt(60.0), 1.0)
    impulse_side = np.sign(state.momentum[60]).astype(np.int8)
    impulse_size = np.abs(state.momentum[60]) >= np.maximum(10.0, 2.0 * sigma60)
    impulse_extreme = np.where(
        impulse_side > 0,
        state.mid >= state.past_high[300],
        state.mid <= state.past_low[300],
    )
    impulse_mask = (
        state.valid
        & (state.block_age >= 300)
        & (state.spread_ticks <= 8)
        & (impulse_side != 0)
        & impulse_size
        & impulse_extreme
        & (state.volume_shock[60] >= 1.5)
    )
    impulse = np.where(impulse_mask, impulse_side, 0).astype(np.int8)

    retrace = np.where(
        impulse_side > 0,
        (state.recent_high5 - state.mid) / TICK_USD,
        (state.mid - state.recent_low5) / TICK_USD,
    )
    exhaustion_mask = (
        state.valid
        & impulse_size
        & (retrace >= 2.0)
        & (-impulse_side * state.trade_imb[5] >= 0.25)
        & (-impulse_side * state.micro_signal >= 0.10)
    )
    exhaustion = np.where(exhaustion_mask, -impulse_side, 0).astype(np.int8)

    breakout_side = np.where(
        state.mid >= state.past_high[900] + TICK_USD,
        1,
        np.where(state.mid <= state.past_low[900] - TICK_USD, -1, 0),
    ).astype(np.int8)
    breakout_mask = (
        state.valid
        & (state.block_age >= 900)
        & (state.spread_ticks <= 8)
        & (breakout_side != 0)
        & (breakout_side * state.momentum[300] >= 15.0)
        & (breakout_side * state.trade_imb[60] >= 0.05)
        & (state.volume_shock[60] >= 1.0)
    )
    breakout = np.where(breakout_mask, breakout_side, 0).astype(np.int8)

    compression_side = np.where(
        state.mid >= state.past_high[300] + TICK_USD,
        1,
        np.where(state.mid <= state.past_low[300] - TICK_USD, -1, 0),
    ).astype(np.int8)
    range_ratio = state.rolling_range_ticks[300] / np.maximum(state.rolling_range_ticks[1_800], 1.0)
    compression_mask = (
        state.valid
        & (state.block_age >= 1_800)
        & (state.spread_ticks <= 8)
        & (compression_side != 0)
        & (range_ratio <= 0.35)
        & (compression_side * state.momentum[60] >= 5.0)
        & (compression_side * state.trade_imb[60] >= 0.05)
    )
    compression = np.where(compression_mask, compression_side, 0).astype(np.int8)

    flow_side = np.sign(state.trade_imb[30]).astype(np.int8)
    flow_mask = (
        state.valid
        & (state.spread_ticks <= 8)
        & (flow_side != 0)
        & (np.abs(state.trade_imb[30]) >= 0.80)
        & (state.volume_shock[30] >= 3.0)
        & np.where(
            flow_side > 0,
            state.mid >= state.past_high[300],
            state.mid <= state.past_low[300],
        )
    )
    flow_shock = np.where(flow_mask, flow_side, 0).astype(np.int8)

    absorption_mask = (
        state.valid
        & (state.spread_ticks <= 8)
        & (flow_side != 0)
        & (np.abs(state.trade_imb[30]) >= 0.70)
        & (state.volume_shock[30] >= 2.0)
        & (flow_side * state.momentum[30] <= 3.0)
        & (-flow_side * state.qimb5 >= 0.10)
        & (-flow_side * state.micro_signal >= 0.10)
    )
    absorption = np.where(absorption_mask, -flow_side, 0).astype(np.int8)

    return {
        "impulse_continuation": refractory(onset_direction(impulse), 120),
        "impulse_exhaustion": refractory(onset_direction(exhaustion), 120),
        "slow_breakout": refractory(onset_direction(breakout), 300),
        "compression_breakout": refractory(onset_direction(compression), 180),
        "flow_shock": refractory(onset_direction(flow_shock), 120),
        "absorption_fade": refractory(onset_direction(absorption), 120),
    }


def write_candidates(path: Path, values: np.ndarray) -> None:
    with path.open("wb") as output:
        with zstd.ZstdCompressor(level=3).stream_writer(output, closefd=False) as writer:
            writer.write(CANDIDATE_MAGIC)
            writer.write(CANDIDATE_DTYPE.itemsize.to_bytes(4, "little"))
            writer.write((1).to_bytes(4, "little"))
            writer.write(values.tobytes())


def build_month(path: Path) -> tuple[Path, Path, int]:
    month = month_from_path(path)
    rows = load_cadence(path)
    state = build_rule_state(rows)
    parts: list[pl.DataFrame] = []
    for candidate_type, direction in candidate_signals(state).items():
        index = np.flatnonzero(direction != 0)
        index = index[(index + 2 < len(rows)) & (index + 2 <= state.block_end[index])]
        if not len(index):
            continue
        parts.append(
            pl.DataFrame(
                {
                    "month": month,
                    "candidate_type": candidate_type,
                    "signal_index": index.astype(np.int64),
                    "candidate_ts": (state.ts[index] + LATENCY_NS).astype(np.uint64),
                    "direction": direction[index].astype(np.int8),
                    "signal_mid": state.mid[index],
                    "signal_spread_ticks": state.spread_ticks[index],
                }
            )
        )
    metadata = pl.concat(parts, how="vertical_relaxed").sort(["candidate_ts", "candidate_type"])
    candidates = np.zeros(metadata.height, dtype=CANDIDATE_DTYPE)
    candidates["decision_ts"] = metadata["candidate_ts"].to_numpy()
    candidates["entry_ts"] = candidates["decision_ts"]
    candidates["exit_ts"] = candidates["decision_ts"]
    candidates["episode"] = np.arange(metadata.height, dtype=np.uint32)
    candidates["day"] = (candidates["decision_ts"] // np.uint64(86_400 * NS_SECOND)).astype(np.int32)
    candidates["direction"] = metadata["direction"].to_numpy()
    candidates["executed"] = 1
    signal_index = metadata["signal_index"].to_numpy().astype(np.int64)
    candidates["bid"] = rows["bid_px"][signal_index]
    candidates["ask"] = rows["ask_px"][signal_index]
    candidate_path = FEATURES / f"l3_rules_{month}.candidates.bin.zst"
    metadata_path = FEATURES / f"l3_rules_{month}.metadata.parquet"
    write_candidates(candidate_path, candidates)
    metadata.write_parquet(metadata_path, compression="zstd")
    return candidate_path, metadata_path, metadata.height


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", type=int, action="append")
    args = parser.parse_args()
    months = tuple(args.month) if args.month else TRAIN_MONTHS
    for path in sorted(FEATURES.glob("*.cadence.bin.zst")):
        month = month_from_path(path)
        if month not in months:
            continue
        candidate, metadata, count = build_month(path)
        print(f"{month}: {count:,} candidates -> {candidate.name} / {metadata.name}", flush=True)


if __name__ == "__main__":
    main()
