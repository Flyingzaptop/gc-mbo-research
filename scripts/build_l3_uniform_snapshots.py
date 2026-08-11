from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from gc_mbo.binary import load_cadence
from gc_mbo.l3_research import dual_side_markouts, match_metadata_indices
from gc_mbo.l3_rules import load_alignment, oriented_l3_summary
from gc_mbo.rule_strategy import build_rule_state
from gc_mbo.seventh_l3 import load_l3
from gc_mbo.usd_poc import month_from_path


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
TRAIN_MONTHS = tuple(range(202510, 202513)) + tuple(range(202601, 202606))


def cadence_path(month: int) -> Path:
    matches = [path for path in FEATURES.glob("*.cadence.bin.zst") if month_from_path(path) == month]
    if len(matches) != 1:
        raise ValueError(f"expected one cadence file for {month}")
    return matches[0]


def build_month(month: int) -> tuple[Path, int]:
    metadata = pl.read_parquet(FEATURES / f"l3_uniform_{month}.metadata.parquet")
    alignment = load_alignment(FEATURES / f"l3_uniform_{month}.alignment.bin.zst")
    l3 = load_l3(FEATURES / f"l3_uniform_{month}.l3.bin.zst")
    matched_index = match_metadata_indices(
        metadata["candidate_ts"].to_numpy(), alignment["candidate_ts"]
    )
    metadata = metadata[matched_index]
    rows = load_cadence(cadence_path(month))
    state = build_rule_state(rows)
    index = metadata["signal_index"].to_numpy()
    summary, names = oriented_l3_summary(l3, pl.Series([1] * len(l3)).to_numpy())
    markouts = dual_side_markouts(rows, metadata, alignment)
    base = metadata.with_columns(
        pl.Series("event_ts", markouts.pop("event_ts")),
        (pl.col("candidate_ts") // (86_400 * 1_000_000_000)).cast(pl.Int32).alias("utc_day"),
    )
    cadence_features = pl.DataFrame(
        {
            "qimb1": state.qimb1[index],
            "qimb5": state.qimb5[index],
            "qimb10": state.qimb10[index],
            "micro_signal": state.micro_signal[index],
            "trade_imb_5": state.trade_imb[5][index],
            "trade_imb_30": state.trade_imb[30][index],
            "trade_imb_60": state.trade_imb[60][index],
            "book_flow_5": state.book_flow[5][index],
            "book_flow_30": state.book_flow[30][index],
            "book_flow_60": state.book_flow[60][index],
            "cancel_flow_10": state.cancel_flow[10][index],
            "momentum_5": state.momentum[5][index],
            "momentum_30": state.momentum[30][index],
            "momentum_60": state.momentum[60][index],
            "momentum_300": state.momentum[300][index],
            "volume_shock_30": state.volume_shock[30][index],
            "volume_shock_60": state.volume_shock[60][index],
        }
    )
    l3_frame = pl.DataFrame({name: summary[:, number] for number, name in enumerate(names)})
    output = FEATURES / f"l3_uniform_{month}.snapshots.parquet"
    pl.concat([base, cadence_features, l3_frame, pl.DataFrame(markouts)], how="horizontal").write_parquet(
        output, compression="zstd"
    )
    return output, len(metadata)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", type=int, action="append")
    args = parser.parse_args()
    months = tuple(args.month) if args.month else TRAIN_MONTHS
    for month in months:
        output, count = build_month(month)
        print(f"{month}: {count:,} -> {output.name}", flush=True)


if __name__ == "__main__":
    main()

