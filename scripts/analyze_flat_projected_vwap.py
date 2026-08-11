from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from gc_mbo.binary import load_cadence, unpack_symbol
from gc_mbo.mbo_lines import TICK_SIZE
from gc_mbo.multiscale_vwap import ScaleSeries, build_scale_series
from gc_mbo.usd_poc import month_from_path


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
OUTPUT = ROOT / "artifacts" / "reports" / "flat_projected_vwap_20m"
PLOTS = ROOT / "artifacts" / "plots" / "flat_projected_vwap_20m"
WINDOW_SECONDS = 1_200
HORIZONS = (60, 120, 180, 240, 300)
PRIMARY_FLAT_TICKS = 1.0
PRIMARY_PRICE_GAP_TICKS = 20.0
PRIMARY_PERSISTENCE_SECONDS = 10
NS_SECOND = 1_000_000_000


def split_for_month(month: int) -> str:
    if month <= 202605:
        return "train"
    if month == 202606:
        return "validation"
    if month == 202607:
        return "test"
    raise ValueError(month)


def projection_fan(rows: np.ndarray) -> tuple[ScaleSeries, dict[int, np.ndarray], np.ndarray]:
    series_by_horizon = {
        horizon: build_scale_series(
            rows,
            WINDOW_SECONDS,
            mechanical_fraction=horizon / WINDOW_SECONDS,
        )
        for horizon in HORIZONS
    }
    base = series_by_horizon[max(HORIZONS)]
    projections = {
        horizon: series.mechanical_vwap for horizon, series in series_by_horizon.items()
    }
    fan_flatness = np.max(
        np.stack(
            [
                np.abs(projections[horizon] - base.vwap) / TICK_SIZE
                for horizon in HORIZONS
            ]
        ),
        axis=0,
    )
    return base, projections, fan_flatness


def contiguous_segments(
    mask: np.ndarray,
    rows: np.ndarray,
    *,
    minimum_rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    continuity = (
        (np.diff(rows["ts"].astype(np.int64)) == NS_SECOND)
        & (rows["symbol"][1:] == rows["symbol"][:-1])
    )
    starts = np.flatnonzero(mask & np.r_[True, (~mask[:-1]) | (~continuity)])
    ends = np.flatnonzero(mask & np.r_[(~mask[1:]) | (~continuity), True])
    keep = ends - starts + 1 >= minimum_rows
    return starts[keep], ends[keep]


def find_segments(
    rows: np.ndarray,
    series: ScaleSeries,
    fan_flatness: np.ndarray,
    *,
    flat_ticks: float,
    price_gap_ticks: float,
    persistence_seconds: int,
) -> tuple[np.ndarray, np.ndarray]:
    gap = np.abs(series.mid - series.vwap) / TICK_SIZE
    mask = (
        series.valid
        & (fan_flatness <= flat_ticks + 1e-9)
        & (gap >= price_gap_ticks - 1e-9)
    )
    return contiguous_segments(mask, rows, minimum_rows=persistence_seconds)


def segment_frame(
    rows: np.ndarray,
    series: ScaleSeries,
    fan_flatness: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    month: int,
) -> pl.DataFrame:
    price_gap = np.abs(series.mid - series.vwap) / TICK_SIZE
    max_gap_index = np.empty(len(starts), dtype=np.int64)
    max_price_gap = np.empty(len(starts), dtype=np.float32)
    max_fan_gap = np.empty(len(starts), dtype=np.float32)
    median_fan_gap = np.empty(len(starts), dtype=np.float32)
    for i, (start, end) in enumerate(zip(starts, ends)):
        local = price_gap[start : end + 1]
        maximum = float(np.max(local))
        max_gap_index[i] = int(start + np.flatnonzero(local == maximum)[-1])
        max_price_gap[i] = maximum
        max_fan_gap[i] = float(np.max(fan_flatness[start : end + 1]))
        median_fan_gap[i] = float(np.median(fan_flatness[start : end + 1]))
    ts = rows["ts"][starts].astype(np.int64)
    return pl.DataFrame(
        {
            "month": np.full(len(starts), month, dtype=np.int32),
            "split": np.full(len(starts), split_for_month(month)),
            "segment_local_index": np.arange(len(starts), dtype=np.int32),
            "symbol": [unpack_symbol(int(value)) for value in rows["symbol"][starts]],
            "start": starts,
            "end": ends,
            "max_gap_index": max_gap_index,
            "duration_seconds": ends - starts + 1,
            "max_price_gap_ticks": max_price_gap,
            "max_projection_fan_gap_ticks": max_fan_gap,
            "median_projection_fan_gap_ticks": median_fan_gap,
            "session_distance_at_max_gap_ticks": (
                np.abs(
                    series.mid[max_gap_index]
                    - series.session_vwap[max_gap_index]
                )
                / TICK_SIZE
            ).astype(np.float32),
            "start_ts": ts,
            "utc_day": ts // (86_400 * NS_SECOND),
        }
    )


def select_examples(frame: pl.DataFrame, count: int = 5) -> list[int]:
    ranked = frame.with_columns(
        (
            pl.col("max_price_gap_ticks")
            * pl.col("duration_seconds").sqrt()
        ).alias("score")
    ).sort("score", descending=True)
    selected: list[int] = []
    used_days: set[int] = set()
    for row in ranked.iter_rows(named=True):
        day = int(row["utc_day"])
        if day in used_days:
            continue
        selected.append(int(row["segment_local_index"]))
        used_days.add(day)
        if len(selected) == count:
            break
    if len(selected) < count:
        for value in ranked["segment_local_index"]:
            value = int(value)
            if value not in selected:
                selected.append(value)
            if len(selected) == count:
                break
    return selected


def plot_example(
    rows: np.ndarray,
    series: ScaleSeries,
    projections: dict[int, np.ndarray],
    fan_flatness: np.ndarray,
    frame: pl.DataFrame,
    local_index: int,
    number: int,
) -> Path:
    item = frame.filter(pl.col("segment_local_index") == local_index).row(0, named=True)
    start, end = int(item["start"]), int(item["end"])
    left, right = max(start - 90, 0), min(end + 91, len(rows))
    times = rows["ts"][left:right].astype("datetime64[ns]")
    start_time = np.datetime64(int(rows["ts"][start]), "ns")
    end_time = np.datetime64(int(rows["ts"][end]), "ns")
    signed_price_gap = (series.mid - series.vwap) / TICK_SIZE

    fig, (price_axis, gap_axis) = plt.subplots(
        2,
        1,
        figsize=(15, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        constrained_layout=True,
    )
    for axis in (price_axis, gap_axis):
        axis.axvspan(start_time, end_time, color="#3776b9", alpha=0.12)
        axis.axvline(start_time, color="#333333", linestyle="--", linewidth=1.0)
        axis.axvline(end_time, color="#333333", linestyle="--", linewidth=1.0)
        axis.grid(alpha=0.18)

    price_axis.plot(times, series.mid[left:right], color="#222222", linewidth=1.0, label="Mid")
    price_axis.plot(times, series.vwap[left:right], color="#7541b5", linewidth=1.5, label="Rolling VWAP 20m")
    fan_colors = ["#9cc5a1", "#70ad7b", "#4a985b", "#258345", "#08702f"]
    for horizon, color in zip(HORIZONS, fan_colors):
        price_axis.plot(
            times,
            projections[horizon][left:right],
            color=color,
            linewidth=0.9 if horizon < max(HORIZONS) else 1.3,
            alpha=0.75,
            linestyle="--",
            label=f"Projected +{horizon}s" if horizon in (60, 180, 300) else None,
        )
    price_axis.plot(times, series.session_vwap[left:right], color="#d17b13", linewidth=1.1, label="Session VWAP")
    price_axis.set_ylabel("GC price (USD/oz)")
    price_axis.legend(loc="best", ncol=3)
    price_axis.set_title(
        f"#{number:02d} flat 20m projection fan | {item['symbol']} | "
        f"T={item['duration_seconds']}s | price gap={item['max_price_gap_ticks']:.1f}t | "
        f"fan max={item['max_projection_fan_gap_ticks']:.2f}t"
    )

    gap_axis.plot(times, signed_price_gap[left:right], color="#7541b5", linewidth=1.1, label="Mid−rolling 20m")
    gap_axis.plot(times, fan_flatness[left:right], color="#08702f", linewidth=1.1, label="max |projection fan−rolling|")
    gap_axis.axhline(PRIMARY_PRICE_GAP_TICKS, color="#b32638", linestyle=":", linewidth=1.0)
    gap_axis.axhline(-PRIMARY_PRICE_GAP_TICKS, color="#b32638", linestyle=":", linewidth=1.0)
    gap_axis.axhline(PRIMARY_FLAT_TICKS, color="#08702f", linestyle=":", linewidth=1.0)
    gap_axis.axhline(0, color="#777777", linewidth=0.8)
    gap_axis.set_ylabel("Gap (ticks)")
    gap_axis.set_xlabel("Time (UTC)")
    gap_axis.legend(loc="best", ncol=2)
    gap_axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=mdates.UTC))
    output = PLOTS / f"example_{number:02d}.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def plot_summary(frame: pl.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    colors = {"train": "#777777", "validation": "#3d6fb4", "test": "#b64b4b"}
    for split, color in colors.items():
        group = frame.filter(pl.col("split") == split)
        if group.height > 8_000:
            group = group.gather_every(max(group.height // 8_000, 1))
        axes[0].scatter(
            group["max_projection_fan_gap_ticks"],
            group["max_price_gap_ticks"],
            s=8,
            alpha=0.25,
            color=color,
            label=split,
        )
        axes[1].hist(
            group["duration_seconds"],
            bins=np.arange(10, 191, 5),
            histtype="step",
            linewidth=1.2,
            color=color,
            label=split,
        )
    axes[0].set_xlabel("Maximum projection-fan deviation (ticks)")
    axes[0].set_ylabel("Maximum |Mid−rolling 20m| (ticks)")
    axes[0].set_title("Qualified flat-projection segments")
    axes[0].grid(alpha=0.18)
    axes[0].legend(loc="best")
    axes[1].set_xlabel("Persistent segment duration (seconds)")
    axes[1].set_ylabel("Segments")
    axes[1].set_title("Duration distribution (10–190s)")
    axes[1].grid(alpha=0.18)
    axes[1].legend(loc="best")
    output = PLOTS / "summary.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def markdown_report(metrics: dict) -> str:
    lines = [
        "# Flat projected VWAP with large 20m price deviation",
        "",
        "Primary definition: for 10 consecutive one-second rows, |Mid−rolling VWAP 20m| >= 20 ticks while every flat-Mid projected 20m VWAP endpoint at +60/+120/+180/+240/+300s remains within 1 tick of the current rolling VWAP.",
        "",
        "This is a causal geometry screen. No trading simulation is performed.",
        "",
        "| Split | Segments | Per active day | Median duration | Median max price gap |",
        "|---|---:|---:|---:|---:|",
    ]
    for split in ("train", "validation", "test"):
        item = metrics["primary"][split]
        lines.append(
            f"| {split} | {item['segments']:,} | {item['segments_per_active_day']:.1f} | "
            f"{item['median_duration_seconds']:.0f}s | {item['median_max_price_gap_ticks']:.1f}t |"
        )
    lines.extend(
        [
            "",
            "## Sensitivity: segments lasting at least 10 seconds",
            "",
            "| Max projection-fan gap | Minimum price gap | Train | Validation | Test |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for flat_ticks in (0.25, 0.5, 1.0, 2.0):
        for price_ticks in (10.0, 20.0, 30.0, 50.0):
            key = f"flat_{flat_ticks:g}_price_{price_ticks:g}"
            item = metrics["sensitivity"][key]
            lines.append(
                f"| {flat_ticks:g}t | {price_ticks:g}t | {item['train']:,} | "
                f"{item['validation']:,} | {item['test']:,} |"
            )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Yes, these states exist and are not rare. The strict 1-tick/20-tick/10-second definition produces multiple examples per active day.",
            "- The stricter 0.5-tick fan still produces persistent examples, so the result is not caused only by a loose definition of 'flat'.",
            "- Here the window mechanics predict that the rolling reference itself will remain nearly stationary even though price is materially displaced. This is the cleanest universe for studying pure price return-to-reference without help from a moving VWAP.",
            "- The screen does not itself say that price will revert; that requires a separate outcome study or the U/S/D classifier.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    files = sorted(FEATURES.glob("*.cadence.bin.zst"))
    frames: list[pl.DataFrame] = []
    sensitivity = {
        f"flat_{flat:g}_price_{price:g}": {split: 0 for split in ("train", "validation", "test")}
        for flat in (0.25, 0.5, 1.0, 2.0)
        for price in (10.0, 20.0, 30.0, 50.0)
    }
    active_days = {split: 0 for split in ("train", "validation", "test")}
    plots: list[dict] = []
    for path in files:
        month = month_from_path(path)
        split = split_for_month(month)
        rows = load_cadence(path)
        series, projections, fan_flatness = projection_fan(rows)
        days = len(np.unique(rows["ts"][series.valid] // (86_400 * NS_SECOND)))
        active_days[split] += days
        starts, ends = find_segments(
            rows,
            series,
            fan_flatness,
            flat_ticks=PRIMARY_FLAT_TICKS,
            price_gap_ticks=PRIMARY_PRICE_GAP_TICKS,
            persistence_seconds=PRIMARY_PERSISTENCE_SECONDS,
        )
        frame = segment_frame(rows, series, fan_flatness, starts, ends, month)
        frames.append(frame)
        for flat in (0.25, 0.5, 1.0, 2.0):
            for price in (10.0, 20.0, 30.0, 50.0):
                local_starts, _ = find_segments(
                    rows,
                    series,
                    fan_flatness,
                    flat_ticks=flat,
                    price_gap_ticks=price,
                    persistence_seconds=PRIMARY_PERSISTENCE_SECONDS,
                )
                sensitivity[f"flat_{flat:g}_price_{price:g}"][split] += len(local_starts)
        if month in (202606, 202607):
            offset = 0 if month == 202606 else 5
            for number, local_index in enumerate(select_examples(frame), start=1 + offset):
                output = plot_example(
                    rows,
                    series,
                    projections,
                    fan_flatness,
                    frame,
                    local_index,
                    number,
                )
                plots.append(
                    {
                        "month": month,
                        "segment_local_index": local_index,
                        "path": str(output.resolve()),
                    }
                )
        print(json.dumps({"month": month, "segments": len(starts)}), flush=True)

    all_segments = pl.concat(frames, how="vertical_relaxed")
    all_segments.write_parquet(OUTPUT / "segments.parquet", compression="zstd")
    primary: dict[str, dict] = {}
    for split in ("train", "validation", "test"):
        group = all_segments.filter(pl.col("split") == split)
        primary[split] = {
            "segments": group.height,
            "active_days": active_days[split],
            "segments_per_active_day": group.height / max(active_days[split], 1),
            "median_duration_seconds": float(group["duration_seconds"].median()),
            "median_max_price_gap_ticks": float(group["max_price_gap_ticks"].median()),
            "p90_max_price_gap_ticks": float(group["max_price_gap_ticks"].quantile(0.90)),
        }
    summary_path = plot_summary(all_segments)
    plots.append({"kind": "summary", "path": str(summary_path.resolve())})
    metrics = {
        "protocol": {
            "rolling_window_seconds": WINDOW_SECONDS,
            "projection_horizons_seconds": list(HORIZONS),
            "projection_assumption": "flat-current-Mid with recent-60s mean volume rate",
            "primary": {
                "maximum_projection_fan_gap_ticks": PRIMARY_FLAT_TICKS,
                "minimum_absolute_price_gap_ticks": PRIMARY_PRICE_GAP_TICKS,
                "minimum_persistence_seconds": PRIMARY_PERSISTENCE_SECONDS,
            },
            "warning": "Causal geometry screen only; no trading outcome is implied.",
        },
        "primary": primary,
        "sensitivity": sensitivity,
        "plots": plots,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (OUTPUT / "report.md").write_text(markdown_report(metrics), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
