from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from analyze_flat_projected_vwap import (
    HORIZONS,
    NS_SECOND,
    PRIMARY_FLAT_TICKS,
    PRIMARY_PERSISTENCE_SECONDS,
    PRIMARY_PRICE_GAP_TICKS,
    projection_fan,
    split_for_month,
)
from gc_mbo.binary import load_cadence
from gc_mbo.flat_vwap_reversion import (
    evaluate_reversion,
    price_is_beyond_rolling_away_from_session,
)
from gc_mbo.mbo_lines import TICK_SIZE
from gc_mbo.usd_poc import month_from_path


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
OUTPUT = ROOT / "artifacts" / "reports" / "flat_vwap_reversion_20m"
PLOTS = ROOT / "artifacts" / "plots" / "flat_vwap_reversion_20m"
COMMISSION_PER_SIDE_USD = 0.25
POSITION_OZ = 1.0
ENTRY_DELAYS = (0, 1)
EXIT_LINES = ("rolling", "projected_300s")


def contiguous_runs(mask: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    continuity = (
        (np.diff(rows["ts"].astype(np.int64)) == NS_SECOND)
        & (rows["symbol"][1:] == rows["symbol"][:-1])
    )
    starts = np.flatnonzero(mask & np.r_[True, (~mask[:-1]) | (~continuity)])
    ends = np.flatnonzero(mask & np.r_[(~mask[1:]) | (~continuity), True])
    keep = ends - starts + 1 >= PRIMARY_PERSISTENCE_SECONDS
    return starts[keep], ends[keep]


def valid_block_ends(rows: np.ndarray, valid: np.ndarray) -> np.ndarray:
    continuity = (
        valid[1:]
        & valid[:-1]
        & (np.diff(rows["ts"].astype(np.int64)) == NS_SECOND)
        & (rows["symbol"][1:] == rows["symbol"][:-1])
    )
    starts = np.flatnonzero(valid & np.r_[True, ~continuity])
    ends = np.flatnonzero(valid & np.r_[~continuity, True])
    end_by_row = np.full(len(rows), -1, dtype=np.int64)
    for start, end in zip(starts, ends):
        end_by_row[start : end + 1] = end
    return end_by_row


def build_month_ledger(path: Path) -> tuple[pl.DataFrame, dict]:
    month = month_from_path(path)
    split = split_for_month(month)
    rows = load_cadence(path)
    series, projections, fan_flatness = projection_fan(rows)
    price_gap = np.abs(series.mid - series.vwap) / TICK_SIZE
    away = price_is_beyond_rolling_away_from_session(series)
    signal_state = (
        series.valid
        & (fan_flatness <= PRIMARY_FLAT_TICKS + 1e-9)
        & (price_gap >= PRIMARY_PRICE_GAP_TICKS - 1e-9)
        & away
    )
    starts, ends = contiguous_runs(signal_state, rows)
    signal_index = starts + PRIMARY_PERSISTENCE_SECONDS - 1
    block_end = valid_block_ends(rows, series.valid)
    records: list[dict] = []
    for local_index, (start, state_end, signal) in enumerate(
        zip(starts, ends, signal_index)
    ):
        signal = int(signal)
        maximum = int(block_end[signal])
        if maximum <= signal:
            continue
        orientation = int(np.sign(series.mid[signal] - series.vwap[signal]))
        gap_change = orientation * (
            (series.mid[signal] - series.vwap[signal])
            - (series.mid[int(start)] - series.vwap[int(start)])
        ) / TICK_SIZE
        for delay in ENTRY_DELAYS:
            for exit_line in EXIT_LINES:
                line = series.vwap if exit_line == "rolling" else projections[300]
                outcome = evaluate_reversion(
                    series,
                    line,
                    signal_index=signal,
                    maximum_index=maximum,
                    entry_delay_seconds=delay,
                    commission_per_side_usd=COMMISSION_PER_SIDE_USD,
                    position_oz=POSITION_OZ,
                )
                if outcome is None:
                    continue
                future_300 = signal + 300
                future_valid = future_300 <= maximum
                actual_rolling_shift_300 = (
                    orientation
                    * (series.vwap[future_300] - series.vwap[signal])
                    / TICK_SIZE
                    if future_valid
                    else np.nan
                )
                actual_price_move_300 = (
                    orientation
                    * (series.mid[future_300] - series.mid[signal])
                    / TICK_SIZE
                    if future_valid
                    else np.nan
                )
                entry_spread_usd = (
                    series.ask[outcome.entry_index] - series.bid[outcome.entry_index]
                )
                static_target_potential = (
                    orientation
                    * (series.mid[outcome.entry_index] - line[signal])
                    * POSITION_OZ
                    - entry_spread_usd * POSITION_OZ
                    - 2 * COMMISSION_PER_SIDE_USD
                )
                records.append(
                    {
                        "month": month,
                        "split": split,
                        "candidate_id": month * 100_000 + local_index,
                        "candidate_local_index": local_index,
                        "state_start_index": int(start),
                        "state_end_index": int(state_end),
                        "signal_index": signal,
                        "entry_index": outcome.entry_index,
                        "exit_index": outcome.exit_index,
                        "entry_delay_seconds": delay,
                        "exit_line": exit_line,
                        "direction": outcome.direction,
                        "crossed": outcome.crossed,
                        "exit_reason": "cross" if outcome.crossed else "data_boundary",
                        "duration_seconds": outcome.duration_seconds,
                        "entry_price": outcome.entry_price,
                        "exit_price": outcome.exit_price,
                        "net_pnl_usd": outcome.net_pnl_usd,
                        "mae_usd": outcome.mae_usd,
                        "mfe_usd": outcome.mfe_usd,
                        "estimated_static_target_pnl_usd": float(static_target_potential),
                        "target_outward_drift_ticks": float(
                            orientation
                            * (line[outcome.exit_index] - line[signal])
                            / TICK_SIZE
                        ),
                        "price_reversion_at_exit_ticks": float(
                            -orientation
                            * (series.mid[outcome.exit_index] - series.mid[signal])
                            / TICK_SIZE
                        ),
                        "actual_rolling_outward_shift_300s_ticks": float(
                            actual_rolling_shift_300
                        ),
                        "actual_price_continuation_300s_ticks": float(
                            actual_price_move_300
                        ),
                        "signal_price_gap_ticks": float(price_gap[signal]),
                        "signal_projection_fan_gap_ticks": float(fan_flatness[signal]),
                        "signal_session_distance_ticks": float(
                            abs(series.mid[signal] - series.session_vwap[signal])
                            / TICK_SIZE
                        ),
                        "gap_change_during_confirmation_ticks": float(gap_change),
                        "entry_spread_ticks": float(
                            (series.ask[outcome.entry_index] - series.bid[outcome.entry_index])
                            / TICK_SIZE
                        ),
                        "exit_spread_ticks": float(
                            (series.ask[outcome.exit_index] - series.bid[outcome.exit_index])
                            / TICK_SIZE
                        ),
                        "entry_ts": int(rows["ts"][outcome.entry_index]),
                        "exit_ts": int(rows["ts"][outcome.exit_index]),
                        "utc_day": int(rows["ts"][outcome.entry_index])
                        // (86_400 * NS_SECOND),
                    }
                )
    active_days = len(np.unique(rows["ts"][series.valid] // (86_400 * NS_SECOND)))
    context = {
        "month": month,
        "rows": rows,
        "series": series,
        "projected": projections[300],
        "fan_flatness": fan_flatness,
        "active_days": active_days,
        "signals": len(starts),
    }
    return pl.DataFrame(records), context


def non_overlapping(frame: pl.DataFrame) -> pl.DataFrame:
    selected: list[dict] = []
    for key in frame.select(
        "month", "entry_delay_seconds", "exit_line"
    ).unique().iter_rows():
        month, delay, exit_line = key
        group = frame.filter(
            (pl.col("month") == month)
            & (pl.col("entry_delay_seconds") == delay)
            & (pl.col("exit_line") == exit_line)
        ).sort(["entry_index", "candidate_id"])
        last_exit = -1
        for row in group.iter_rows(named=True):
            if int(row["entry_index"]) <= last_exit:
                continue
            selected.append(row)
            last_exit = int(row["exit_index"])
    return pl.DataFrame(selected, schema=frame.schema)


def finite(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def summarize(frame: pl.DataFrame, active_days: int) -> dict:
    if not frame.height:
        return {"trades": 0}
    pnl = finite(frame["net_pnl_usd"].to_numpy())
    duration = frame["duration_seconds"].to_numpy()
    mae = frame["mae_usd"].to_numpy()
    mfe = frame["mfe_usd"].to_numpy()
    static_potential = frame["estimated_static_target_pnl_usd"].to_numpy()
    target_drift = frame["target_outward_drift_ticks"].to_numpy()
    rolling_shift_300 = finite(
        frame["actual_rolling_outward_shift_300s_ticks"].to_numpy()
    )
    price_move_300 = finite(
        frame["actual_price_continuation_300s_ticks"].to_numpy()
    )
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    crossed = frame["crossed"].to_numpy()
    return {
        "trades": frame.height,
        "trades_per_active_day": frame.height / max(active_days, 1),
        "crossed_pct": float(100 * np.mean(crossed)),
        "crossed_within_pct": {
            str(horizon): float(100 * np.mean(crossed & (duration <= horizon)))
            for horizon in (30, 60, 120, 300, 600, 1800)
        },
        "duration_seconds": {
            "median": float(np.median(duration)),
            "p75": float(np.quantile(duration, 0.75)),
            "p90": float(np.quantile(duration, 0.90)),
            "p95": float(np.quantile(duration, 0.95)),
            "maximum": int(np.max(duration)),
        },
        "net_pnl_usd": {
            "total": float(np.sum(pnl)),
            "per_active_day": float(np.sum(pnl) / max(active_days, 1)),
            "mean": float(np.mean(pnl)),
            "median": float(np.median(pnl)),
            "win_rate_pct": float(100 * np.mean(pnl > 0)),
            "profit_factor": float(np.sum(wins) / max(-np.sum(losses), 1e-12)),
            "p05": float(np.quantile(pnl, 0.05)),
            "worst": float(np.min(pnl)),
        },
        "risk_usd": {
            "median_mae": float(np.median(mae)),
            "p10_mae": float(np.quantile(mae, 0.10)),
            "p05_mae": float(np.quantile(mae, 0.05)),
            "worst_mae": float(np.min(mae)),
            "median_mfe": float(np.median(mfe)),
            "p90_mfe": float(np.quantile(mfe, 0.90)),
            "mae_below_minus_2_pct": float(100 * np.mean(mae <= -2.0)),
            "mae_below_minus_5_pct": float(100 * np.mean(mae <= -5.0)),
        },
        "mechanism": {
            "median_estimated_static_target_pnl_usd": float(
                np.median(static_potential)
            ),
            "median_target_outward_drift_ticks_at_exit": float(
                np.median(target_drift)
            ),
            "p90_target_outward_drift_ticks_at_exit": float(
                np.quantile(target_drift, 0.90)
            ),
            "median_actual_rolling_outward_shift_300s_ticks": float(
                np.median(rolling_shift_300)
            ) if len(rolling_shift_300) else None,
            "p90_actual_rolling_outward_shift_300s_ticks": float(
                np.quantile(rolling_shift_300, 0.90)
            ) if len(rolling_shift_300) else None,
            "median_actual_price_continuation_300s_ticks": float(
                np.median(price_move_300)
            ) if len(price_move_300) else None,
        },
    }


def paired_comparison(frame: pl.DataFrame, split: str, delay: int) -> dict:
    subset = frame.filter(
        (pl.col("split") == split) & (pl.col("entry_delay_seconds") == delay)
    )
    rolling = subset.filter(pl.col("exit_line") == "rolling").select(
        "candidate_id",
        pl.col("duration_seconds").alias("rolling_duration"),
        pl.col("net_pnl_usd").alias("rolling_pnl"),
    )
    mechanical = subset.filter(pl.col("exit_line") == "projected_300s").select(
        "candidate_id",
        pl.col("duration_seconds").alias("mechanical_duration"),
        pl.col("net_pnl_usd").alias("mechanical_pnl"),
    )
    joined = rolling.join(mechanical, on="candidate_id", how="inner")
    return {
        "pairs": joined.height,
        "mechanical_exits_faster_pct": float(
            100 * (joined["mechanical_duration"] < joined["rolling_duration"]).mean()
        ),
        "same_exit_time_pct": float(
            100 * (joined["mechanical_duration"] == joined["rolling_duration"]).mean()
        ),
        "median_duration_delta_mechanical_minus_rolling_seconds": float(
            (joined["mechanical_duration"] - joined["rolling_duration"]).median()
        ),
        "median_pnl_delta_mechanical_minus_rolling_usd": float(
            (joined["mechanical_pnl"] - joined["rolling_pnl"]).median()
        ),
        "mechanical_pnl_better_pct": float(
            100 * (joined["mechanical_pnl"] > joined["rolling_pnl"]).mean()
        ),
    }


def select_plot_candidates(frame: pl.DataFrame, month: int, count: int = 5) -> list[int]:
    paired = frame.filter(
        (pl.col("month") == month)
        & (pl.col("entry_delay_seconds") == 0)
        & (pl.col("exit_line") == "rolling")
        & pl.col("crossed")
        & (pl.col("duration_seconds") <= 1_800)
    ).sort("net_pnl_usd")
    if not paired.height:
        return []
    positions = np.linspace(0, paired.height - 1, count, dtype=np.int64)
    return [int(paired["candidate_id"][int(position)]) for position in positions]


def plot_trade(
    context: dict,
    ledger: pl.DataFrame,
    candidate_id: int,
    number: int,
) -> Path:
    rows = context["rows"]
    series = context["series"]
    projected = context["projected"]
    rolling = ledger.filter(
        (pl.col("candidate_id") == candidate_id)
        & (pl.col("entry_delay_seconds") == 0)
        & (pl.col("exit_line") == "rolling")
    ).row(0, named=True)
    mechanical = ledger.filter(
        (pl.col("candidate_id") == candidate_id)
        & (pl.col("entry_delay_seconds") == 0)
        & (pl.col("exit_line") == "projected_300s")
    ).row(0, named=True)
    entry = int(rolling["entry_index"])
    rolling_exit = int(rolling["exit_index"])
    mechanical_exit = int(mechanical["exit_index"])
    last_exit = max(rolling_exit, mechanical_exit)
    left, right = max(entry - 60, 0), min(last_exit + 61, len(rows))
    times = rows["ts"][left:right].astype("datetime64[ns]")

    def event_time(index: int) -> np.datetime64:
        return np.datetime64(int(rows["ts"][index]), "ns")

    entry_time = event_time(entry)
    rolling_exit_time = event_time(rolling_exit)
    mechanical_exit_time = event_time(mechanical_exit)
    direction = int(rolling["direction"])
    entry_px = float(rolling["entry_price"])

    fig, (price_axis, pnl_axis) = plt.subplots(
        2,
        1,
        figsize=(15, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        constrained_layout=True,
    )
    for axis in (price_axis, pnl_axis):
        axis.axvline(entry_time, color="#222222", linestyle="--", linewidth=1.1)
        axis.axvline(rolling_exit_time, color="#7541b5", linestyle="--", linewidth=1.1)
        axis.axvline(mechanical_exit_time, color="#16864b", linestyle=":", linewidth=1.2)
        axis.grid(alpha=0.18)
    price_axis.plot(times, series.mid[left:right], color="#222222", linewidth=1.0, label="Mid")
    price_axis.plot(times, series.vwap[left:right], color="#7541b5", linewidth=1.4, label="Rolling VWAP 20m")
    price_axis.plot(times, projected[left:right], color="#16864b", linestyle="--", linewidth=1.3, label="Projected VWAP +300s")
    price_axis.plot(times, series.session_vwap[left:right], color="#d17b13", linewidth=1.1, label="Session VWAP")
    price_axis.scatter([entry_time], [entry_px], color="#222222", marker="^" if direction > 0 else "v", s=55, zorder=5, label="BBO entry")
    price_axis.scatter([rolling_exit_time], [rolling["exit_price"]], color="#7541b5", marker="x", s=50, zorder=5, label="Rolling exit")
    price_axis.scatter([mechanical_exit_time], [mechanical["exit_price"]], color="#16864b", marker="+", s=65, zorder=5, label="Projected exit")
    price_axis.set_ylabel("GC price (USD/oz)")
    price_axis.legend(loc="best", ncol=3)
    price_axis.set_title(
        f"#{number:02d} {'LONG' if direction > 0 else 'SHORT'} return trade | "
        f"rolling ${rolling['net_pnl_usd']:+.2f}/{rolling['duration_seconds']}s | "
        f"projected ${mechanical['net_pnl_usd']:+.2f}/{mechanical['duration_seconds']}s"
    )

    liquidation = series.bid[left:right] if direction > 0 else series.ask[left:right]
    path_pnl = direction * (liquidation - entry_px) * POSITION_OZ - 2 * COMMISSION_PER_SIDE_USD
    pnl_axis.plot(times, path_pnl, color="#3d6fb4", linewidth=1.1, label="Liquidation PnL")
    pnl_axis.axhline(0, color="#777777", linewidth=0.8)
    pnl_axis.set_ylabel("Net liquidation PnL (USD)")
    pnl_axis.set_xlabel("Time (UTC)")
    pnl_axis.legend(loc="best")
    pnl_axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=mdates.UTC))
    output = PLOTS / f"trade_{number:02d}.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def plot_summary(sequential: pl.DataFrame) -> Path:
    test = sequential.filter(
        (pl.col("split") == "test") & (pl.col("entry_delay_seconds") == 0)
    )
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
    colors = {"rolling": "#7541b5", "projected_300s": "#16864b"}
    for line, color in colors.items():
        group = test.filter(pl.col("exit_line") == line)
        duration = np.sort(group["duration_seconds"].to_numpy())
        pnl = group["net_pnl_usd"].to_numpy()
        axes[0].plot(duration, np.linspace(0, 100, len(duration)), color=color, label=line)
        axes[1].hist(pnl, bins=50, histtype="step", linewidth=1.3, color=color, label=line)
        axes[2].scatter(group["mae_usd"], pnl, s=10, alpha=0.35, color=color, label=line)
    axes[0].set_xscale("symlog", linthresh=60)
    axes[0].set_xlabel("Hold to crossing (seconds)")
    axes[0].set_ylabel("Cumulative share (%)")
    axes[0].set_title("July duration")
    axes[1].set_xlabel("Net PnL per trade (USD)")
    axes[1].set_ylabel("Trades")
    axes[1].set_title("July PnL")
    axes[2].set_xlabel("MAE before exit (USD)")
    axes[2].set_ylabel("Net PnL (USD)")
    axes[2].set_title("July risk vs outcome")
    for axis in axes:
        axis.grid(alpha=0.18)
        axis.legend(loc="best")
    output = PLOTS / "summary.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def markdown_report(metrics: dict) -> str:
    lines = [
        "# Flat 20m VWAP reversion diagnostic",
        "",
        "Causal signal: the full +60/+120/+180/+240/+300s flat-Mid projection fan stays within 1 tick of rolling VWAP 20m, |Mid - rolling| is at least 20 ticks, and the axis ordering is session VWAP -> rolling VWAP -> Mid (or reversed) for 10 consecutive seconds. Entry occurs only on the 10th row.",
        "",
        "Direction is toward the VWAPs. Long enters at Ask and exits at Bid; short enters at Bid and exits at Ask. The cadence BBO supplies the variable spread. Fixed commission is $0.25 per side for 0.01 lot (1 oz). No broker orders are placed.",
        "",
        "Primary results below enforce at most one open position per exit variant. A missing crossing is forced out only at the end of the contiguous valid data block and is reported through crossing coverage.",
        "",
        "## Zero-delay cadence execution",
        "",
        "| Split | Exit | Trades/day | Cross <=120s | Cross <=300s | Median hold | P90 hold | Total PnL | PnL/day | Mean/trade | Win rate | PF | Median MAE | P05 MAE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "validation", "test"):
        for exit_line in EXIT_LINES:
            item = metrics["sequential"][split]["0"][exit_line]
            lines.append(
                f"| {split} | {exit_line} | {item['trades_per_active_day']:.1f} | "
                f"{item['crossed_within_pct']['120']:.1f}% | {item['crossed_within_pct']['300']:.1f}% | "
                f"{item['duration_seconds']['median']:.0f}s | {item['duration_seconds']['p90']:.0f}s | "
                f"${item['net_pnl_usd']['total']:+.2f} | ${item['net_pnl_usd']['per_active_day']:+.2f} | "
                f"${item['net_pnl_usd']['mean']:+.2f} | {item['net_pnl_usd']['win_rate_pct']:.1f}% | "
                f"{item['net_pnl_usd']['profit_factor']:.2f} | ${item['risk_usd']['median_mae']:+.2f} | "
                f"${item['risk_usd']['p05_mae']:+.2f} |"
            )
    lines.extend(
        [
            "",
            "## +1 second entry stress",
            "",
            "| Split | Exit | Trades | Total PnL | Mean/trade | Win rate | PF |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for split in ("train", "validation", "test"):
        for exit_line in EXIT_LINES:
            item = metrics["sequential"][split]["1"][exit_line]
            lines.append(
                f"| {split} | {exit_line} | {item['trades']:,} | ${item['net_pnl_usd']['total']:+.2f} | "
                f"${item['net_pnl_usd']['mean']:+.2f} | {item['net_pnl_usd']['win_rate_pct']:.1f}% | "
                f"{item['net_pnl_usd']['profit_factor']:.2f} |"
            )
    lines.extend(
        [
            "",
            "## Why the apparent potential is not captured",
            "",
            "| Split | Exit | Static-target estimate | Actual rolling outward shift at 300s | P90 rolling shift | Target outward drift by exit |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for split in ("train", "validation", "test"):
        for exit_line in EXIT_LINES:
            item = metrics["sequential"][split]["0"][exit_line]["mechanism"]
            lines.append(
                f"| {split} | {exit_line} | ${item['median_estimated_static_target_pnl_usd']:+.2f} | "
                f"{item['median_actual_rolling_outward_shift_300s_ticks']:+.1f}t | "
                f"{item['p90_actual_rolling_outward_shift_300s_ticks']:+.1f}t | "
                f"{item['median_target_outward_drift_ticks_at_exit']:+.1f}t |"
            )
    lines.extend(
        [
            "",
            "The static-target estimate is what the entry appears to offer if the reference truly stays fixed, after the observed entry spread and $0.50 roundtrip commission. Positive outward shift means the factual rolling VWAP chased the displaced price instead of remaining horizontal.",
        ]
    )
    lines.extend(
        [
            "",
            "## Paired exit comparison on identical independent signals",
            "",
            "| Split | Delay | Pairs | Mechanical faster | Same time | Median duration delta | Median PnL delta | Mechanical PnL better |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for split in ("train", "validation", "test"):
        for delay in ENTRY_DELAYS:
            item = metrics["paired"][split][str(delay)]
            lines.append(
                f"| {split} | {delay}s | {item['pairs']:,} | {item['mechanical_exits_faster_pct']:.1f}% | "
                f"{item['same_exit_time_pct']:.1f}% | {item['median_duration_delta_mechanical_minus_rolling_seconds']:+.0f}s | "
                f"${item['median_pnl_delta_mechanical_minus_rolling_usd']:+.2f} | "
                f"{item['mechanical_pnl_better_pct']:.1f}% |"
            )
    test_rolling = metrics["sequential"]["test"]["0"]["rolling"]
    test_mechanical = metrics["sequential"]["test"]["0"]["projected_300s"]
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            "The displacement does usually meet either moving reference eventually, but it is not a short-horizon mean-reversion trigger. On test, only "
            f"{test_rolling['crossed_within_pct']['120']:.1f}% of rolling crossings and "
            f"{test_mechanical['crossed_within_pct']['120']:.1f}% of mechanical crossings occur within 120 seconds. "
            f"Median holds are {test_rolling['duration_seconds']['median']:.0f}s and "
            f"{test_mechanical['duration_seconds']['median']:.0f}s respectively.",
            "",
            "Both automatic exits lose money on train, validation, and test. The initial static target looks positive, but the factual rolling VWAP and the recursively recomputed mechanical line move outward after entry; many crossings are caused partly by target chase rather than price returning to the original reference. A minority of trend-continuation cases produces adverse excursions much larger than the apparent target and dominates the positive median trades.",
            "",
            "The mechanical exit is the better risk-control choice: it is usually faster and trims the loss tail. The rolling exit captures slightly more PnL on a typical identical signal, but holds substantially longer. Neither is a profitable entry rule without a separate causal contraction/timing filter.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    files = sorted(FEATURES.glob("*.cadence.bin.zst"))
    ledgers: list[pl.DataFrame] = []
    active_days = defaultdict(int)
    plot_context: dict[int, dict] = {}
    for path in files:
        ledger, context = build_month_ledger(path)
        ledgers.append(ledger)
        split = split_for_month(context["month"])
        active_days[split] += context["active_days"]
        if context["month"] in (202606, 202607):
            plot_context[context["month"]] = context
        print(
            json.dumps(
                {
                    "month": context["month"],
                    "signals": context["signals"],
                    "outcomes": ledger.height,
                }
            ),
            flush=True,
        )
    independent = pl.concat(ledgers, how="vertical_relaxed")
    sequential = non_overlapping(independent)
    independent.write_parquet(OUTPUT / "independent_ledger.parquet", compression="zstd")
    sequential.write_parquet(OUTPUT / "sequential_ledger.parquet", compression="zstd")

    sequential_metrics: dict[str, dict] = {}
    for split in ("train", "validation", "test"):
        sequential_metrics[split] = {}
        for delay in ENTRY_DELAYS:
            sequential_metrics[split][str(delay)] = {}
            for exit_line in EXIT_LINES:
                group = sequential.filter(
                    (pl.col("split") == split)
                    & (pl.col("entry_delay_seconds") == delay)
                    & (pl.col("exit_line") == exit_line)
                )
                sequential_metrics[split][str(delay)][exit_line] = summarize(
                    group, active_days[split]
                )
    paired = {
        split: {
            str(delay): paired_comparison(independent, split, delay)
            for delay in ENTRY_DELAYS
        }
        for split in ("train", "validation", "test")
    }

    plot_manifest: list[dict] = []
    number = 1
    for month in (202606, 202607):
        for candidate_id in select_plot_candidates(independent, month):
            output = plot_trade(
                plot_context[month], independent, candidate_id, number
            )
            plot_manifest.append(
                {
                    "month": month,
                    "candidate_id": candidate_id,
                    "path": str(output.resolve()),
                }
            )
            number += 1
    summary_path = plot_summary(sequential)
    plot_manifest.append({"kind": "summary", "path": str(summary_path.resolve())})

    metrics = {
        "protocol": {
            "window_seconds": 1_200,
            "projection_horizons_seconds": list(HORIZONS),
            "maximum_projection_fan_gap_ticks": PRIMARY_FLAT_TICKS,
            "minimum_price_gap_ticks": PRIMARY_PRICE_GAP_TICKS,
            "persistence_seconds": PRIMARY_PERSISTENCE_SECONDS,
            "session_geometry": "session -> rolling -> price, or reversed",
            "entry": "10th qualifying 1s cadence row; corresponding BBO side",
            "exits": list(EXIT_LINES),
            "commission_per_side_usd": COMMISSION_PER_SIDE_USD,
            "position_oz": POSITION_OZ,
            "warning": "CME GC historical diagnostic; not cTrader execution and no orders.",
        },
        "active_days": dict(active_days),
        "sequential": sequential_metrics,
        "paired": paired,
        "plots": plot_manifest,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (OUTPUT / "report.md").write_text(markdown_report(metrics), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
