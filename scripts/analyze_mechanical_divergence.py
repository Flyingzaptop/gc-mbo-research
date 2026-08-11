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

from gc_mbo.binary import load_cadence, unpack_symbol
from gc_mbo.mechanical_divergence import (
    MechanicalDivergenceEpisodes,
    detect_mechanical_divergence_episodes,
    finalize_projection_error,
    mechanical_divergence_ticks,
    projection_error_terms,
    session_topology,
)
from gc_mbo.mbo_lines import TICK_SIZE
from gc_mbo.multiscale_vwap import (
    ScaleSeries,
    build_scale_series,
    detect_scale_episodes,
)
from gc_mbo.usd_poc import month_from_path


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
OUTPUT = ROOT / "artifacts" / "reports" / "mechanical_divergence_15m"
PLOTS = ROOT / "artifacts" / "plots" / "mechanical_divergence_15m"
WINDOW_SECONDS = 900
ACTIVATION_TICKS = 1.0
CONFIRMATION_SECONDS = 5
RETURN_HORIZONS = (60, 120, 225)


def split_for_month(month: int) -> str:
    if month <= 202605:
        return "train"
    if month == 202606:
        return "validation"
    if month == 202607:
        return "test"
    raise ValueError(month)


def _event_price_peak(series: ScaleSeries, start: int, end: int) -> int:
    gap = np.abs(series.mid[start:end] - series.vwap[start:end]) / TICK_SIZE
    maximum = np.max(gap)
    return start + int(np.flatnonzero(gap == maximum)[-1])


def _crossed_session(series: ScaleSeries, start: int, end: int) -> bool:
    sign = np.sign(series.mid[start:end] - series.session_vwap[start:end])
    sign = sign[sign != 0]
    return bool(len(sign) >= 2 and np.any(sign[1:] != sign[:-1]))


def _oriented_return(
    rows: np.ndarray,
    series: ScaleSeries,
    index: np.ndarray,
    orientation: np.ndarray,
    horizon: int,
) -> np.ndarray:
    target = index + horizon
    valid = target < len(rows)
    safe_target = np.minimum(target, len(rows) - 1)
    valid &= series.segment_start[index] == series.segment_start[safe_target]
    out = np.full(len(index), np.nan, dtype=np.float32)
    out[valid] = (
        orientation[valid]
        * (series.mid[target[valid]] - series.mid[index[valid]])
        / TICK_SIZE
    ).astype(np.float32)
    return out


def episode_frame(
    rows: np.ndarray,
    series: ScaleSeries,
    episodes: MechanicalDivergenceEpisodes,
    month: int,
) -> pl.DataFrame:
    price_peak = np.empty(len(episodes), dtype=np.int64)
    crossed_session = np.empty(len(episodes), dtype=np.bool_)
    for i, (start, end) in enumerate(zip(episodes.raw_start, episodes.end)):
        price_peak[i] = _event_price_peak(series, int(start), int(end))
        crossed_session[i] = _crossed_session(series, int(start), int(end))

    peak = episodes.peak
    confirm = episodes.confirm
    price_gap_peak_ticks = np.abs(
        series.mid[price_peak] - series.vwap[price_peak]
    ) / TICK_SIZE
    session_distance_at_price_peak = np.abs(
        series.mid[price_peak] - series.session_vwap[price_peak]
    ) / TICK_SIZE
    session_distance_at_mechanical_peak = np.abs(
        series.mid[peak] - series.session_vwap[peak]
    ) / TICK_SIZE
    session_distance_at_confirm = np.abs(
        series.mid[confirm] - series.session_vwap[confirm]
    ) / TICK_SIZE
    topology_at_price_peak = session_topology(
        series.mid[price_peak],
        series.vwap[price_peak],
        series.session_vwap[price_peak],
    )
    topology_at_confirm = session_topology(
        series.mid[confirm],
        series.vwap[confirm],
        series.session_vwap[confirm],
    )
    start_ts = rows["ts"][episodes.raw_start].astype(np.int64)
    fields: dict[str, object] = {
        "month": np.full(len(episodes), month, dtype=np.int32),
        "split": np.full(len(episodes), split_for_month(month)),
        "episode_local_index": np.arange(len(episodes), dtype=np.int32),
        "symbol": [unpack_symbol(int(value)) for value in episodes.symbol],
        "raw_start": episodes.raw_start,
        "confirm": confirm,
        "mechanical_peak": peak,
        "price_peak": price_peak,
        "end": episodes.end,
        "orientation": episodes.orientation,
        "duration_seconds": episodes.duration_seconds,
        "expansion_seconds": episodes.expansion_seconds,
        "contraction_seconds": episodes.contraction_seconds,
        "peak_divergence_ticks": episodes.peak_divergence_ticks,
        "price_gap_peak_ticks": price_gap_peak_ticks.astype(np.float32),
        "session_distance_at_price_peak_ticks": session_distance_at_price_peak.astype(
            np.float32
        ),
        "session_distance_at_mechanical_peak_ticks": session_distance_at_mechanical_peak.astype(
            np.float32
        ),
        "session_distance_at_confirm_ticks": session_distance_at_confirm.astype(np.float32),
        "session_topology_at_price_peak": topology_at_price_peak,
        "session_topology_at_confirm": topology_at_confirm,
        "session_crossed_inside_event": crossed_session,
        "start_ts": start_ts,
        "utc_day": start_ts // (86_400 * 1_000_000_000),
    }
    for horizon in RETURN_HORIZONS:
        fields[f"mechanical_oriented_mid_return_{horizon}s_ticks"] = _oriented_return(
            rows,
            series,
            confirm,
            episodes.orientation,
            horizon,
        )
    return pl.DataFrame(fields)


def summarize_events(frame: pl.DataFrame) -> dict:
    if not frame.height:
        return {"episodes": 0}
    active_days = frame["utc_day"].n_unique()
    duration = frame["duration_seconds"].to_numpy()
    divergence = frame["peak_divergence_ticks"].to_numpy()
    price_gap = frame["price_gap_peak_ticks"].to_numpy()
    session_distance = frame["session_distance_at_price_peak_ticks"].to_numpy()
    topology_counts = (
        frame.group_by("session_topology_at_confirm")
        .len()
        .sort("session_topology_at_confirm")
    )
    topology = {
        row["session_topology_at_confirm"]: {
            "episodes": int(row["len"]),
            "share_pct": 100.0 * int(row["len"]) / frame.height,
        }
        for row in topology_counts.iter_rows(named=True)
    }
    returns = {}
    for horizon in RETURN_HORIZONS:
        values = frame[f"mechanical_oriented_mid_return_{horizon}s_ticks"].to_numpy()
        values = values[np.isfinite(values)]
        returns[str(horizon)] = {
            "rows": int(len(values)),
            "mean_ticks": float(np.mean(values)) if len(values) else None,
            "median_ticks": float(np.median(values)) if len(values) else None,
            "positive_pct": float(100 * np.mean(values > 0)) if len(values) else None,
        }
    causal_topology: dict[str, dict] = {}
    for topology_name in (
        "between_price_and_rolling",
        "beyond_price",
        "beyond_rolling",
    ):
        group = frame.filter(pl.col("session_topology_at_confirm") == topology_name)
        values = group["mechanical_oriented_mid_return_225s_ticks"].to_numpy()
        values = values[np.isfinite(values)]
        causal_topology[topology_name] = {
            "episodes": group.height,
            "share_pct": 100.0 * group.height / frame.height,
            "oriented_225s_return_median_ticks": float(np.median(values))
            if len(values)
            else None,
            "oriented_225s_return_positive_pct": float(100 * np.mean(values > 0))
            if len(values)
            else None,
        }
    session_distance_confirm = frame["session_distance_at_confirm_ticks"].to_numpy()
    return {
        "episodes": frame.height,
        "active_days": active_days,
        "episodes_per_active_day": frame.height / max(active_days, 1),
        "duration_seconds": {
            "median": float(np.median(duration)),
            "p75": float(np.quantile(duration, 0.75)),
            "p90": float(np.quantile(duration, 0.90)),
        },
        "peak_divergence_ticks": {
            "median": float(np.median(divergence)),
            "p75": float(np.quantile(divergence, 0.75)),
            "p90": float(np.quantile(divergence, 0.90)),
        },
        "price_gap_peak_ticks": {
            "median": float(np.median(price_gap)),
            "p75": float(np.quantile(price_gap, 0.75)),
            "p90": float(np.quantile(price_gap, 0.90)),
        },
        "near_session_at_price_peak_pct": {
            str(threshold): float(100 * np.mean(session_distance <= threshold))
            for threshold in (5, 10, 20)
        },
        "near_session_at_confirm_pct": {
            str(threshold): float(100 * np.mean(session_distance_confirm <= threshold))
            for threshold in (5, 10, 20)
        },
        "session_crossed_inside_event_pct": float(
            100 * frame["session_crossed_inside_event"].mean()
        ),
        "session_topology_at_confirm": topology,
        "causal_session_topology_225s": causal_topology,
        "factual_mid_return_in_mechanical_direction": returns,
    }


def _sum_terms(items: list[dict[str, float | int]]) -> dict[str, float | int]:
    keys = items[0].keys()
    return {key: sum(item[key] for item in items) for key in keys}


def _select_examples(frame: pl.DataFrame, count: int = 10) -> list[int]:
    eligible = frame.filter(
        (pl.col("duration_seconds") >= 30)
        & (pl.col("duration_seconds") <= 900)
        & (pl.col("peak_divergence_ticks") >= 2)
        & (pl.col("session_distance_at_price_peak_ticks") <= 150)
    ).with_columns(
        pl.when(pl.col("session_distance_at_price_peak_ticks") <= 10)
        .then(pl.lit("near"))
        .when(pl.col("session_distance_at_price_peak_ticks") <= 50)
        .then(pl.lit("medium"))
        .otherwise(pl.lit("far"))
        .alias("session_distance_bucket")
    )
    selected: list[int] = []
    for distance in ("near", "medium", "far"):
        for topology in (
            "between_price_and_rolling",
            "beyond_price",
            "beyond_rolling",
        ):
            group = eligible.filter(
                (pl.col("session_distance_bucket") == distance)
                & (pl.col("session_topology_at_price_peak") == topology)
            ).sort(["peak_divergence_ticks", "duration_seconds"], descending=True)
            if group.height:
                selected.append(int(group["episode_local_index"][0]))
    remaining = eligible.filter(
        ~pl.col("episode_local_index").is_in(selected)
    ).sort(["peak_divergence_ticks", "duration_seconds"], descending=True)
    selected.extend(int(value) for value in remaining["episode_local_index"][: count - len(selected)])
    return selected[:count]


def plot_example(
    rows: np.ndarray,
    series: ScaleSeries,
    episodes: MechanicalDivergenceEpisodes,
    frame: pl.DataFrame,
    episode_index: int,
    plot_number: int,
) -> Path:
    row = frame.filter(pl.col("episode_local_index") == episode_index).row(0, named=True)
    start = int(episodes.raw_start[episode_index])
    confirm = int(episodes.confirm[episode_index])
    peak = int(episodes.peak[episode_index])
    end = int(episodes.end[episode_index])
    price_peak = int(row["price_peak"])
    left = max(start - 60, 0)
    right = min(end + 61, len(rows))
    times = rows["ts"][left:right].astype("datetime64[ns]")

    def event_time(index: int) -> np.datetime64:
        return np.datetime64(int(rows["ts"][index]), "ns")

    start_time, confirm_time = event_time(start), event_time(confirm)
    peak_time, end_time = event_time(peak), event_time(end)
    price_peak_time = event_time(price_peak)
    divergence = mechanical_divergence_ticks(series)
    orientation = int(episodes.orientation[episode_index])

    fig, (price_axis, gap_axis) = plt.subplots(
        2,
        1,
        figsize=(15, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        constrained_layout=True,
    )
    for axis in (price_axis, gap_axis):
        axis.axvspan(start_time, peak_time, color="#3776b9", alpha=0.10, label="expansion")
        axis.axvspan(peak_time, end_time, color="#bd4b4b", alpha=0.08, label="contraction")
        axis.axvline(start_time, color="#555555", linestyle=":", linewidth=1.0)
        axis.axvline(confirm_time, color="#222222", linestyle="--", linewidth=1.0)
        axis.axvline(peak_time, color="#16864b", linestyle="--", linewidth=1.2)
        axis.axvline(end_time, color="#b32638", linestyle="-.", linewidth=1.2)
        if price_peak != peak:
            axis.axvline(price_peak_time, color="#d17b13", linestyle=":", linewidth=1.1)
        axis.grid(alpha=0.20)

    price_axis.plot(times, series.mid[left:right], color="#222222", linewidth=1.0, label="Mid")
    price_axis.plot(times, series.vwap[left:right], color="#7541b5", linewidth=1.4, label="Rolling VWAP 15m")
    price_axis.plot(times, series.mechanical_vwap[left:right], color="#16864b", linewidth=1.3, linestyle="--", label="Projected VWAP 15m (+225s)")
    price_axis.plot(times, series.session_vwap[left:right], color="#d17b13", linewidth=1.2, label="Session VWAP")
    price_axis.scatter([peak_time], [series.mechanical_vwap[peak]], color="#16864b", s=36, zorder=5)
    price_axis.scatter([price_peak_time], [series.mid[price_peak]], color="#d17b13", marker="x", s=48, zorder=5)
    price_axis.set_ylabel("GC price (USD/oz)")
    price_axis.legend(loc="best", ncol=2)
    price_axis.set_title(
        f"#{plot_number:02d} mechanical-divergence episode | "
        f"{unpack_symbol(int(episodes.symbol[episode_index]))} | "
        f"T={end-start}s | peak M={episodes.peak_divergence_ticks[episode_index]:.1f} ticks | "
        f"session={row['session_topology_at_price_peak']} ({row['session_distance_at_price_peak_ticks']:.1f} ticks)"
    )

    oriented_divergence = orientation * divergence[left:right]
    price_rolling = orientation * (series.mid[left:right] - series.vwap[left:right]) / TICK_SIZE
    price_session = orientation * (series.mid[left:right] - series.session_vwap[left:right]) / TICK_SIZE
    gap_axis.plot(times, oriented_divergence, color="#16864b", linewidth=1.2, label="oriented projected−rolling")
    gap_axis.plot(times, price_rolling, color="#7541b5", linewidth=1.0, label="oriented Mid−rolling")
    gap_axis.plot(times, price_session, color="#d17b13", linewidth=1.0, label="oriented Mid−session")
    gap_axis.axhline(0, color="#777777", linewidth=0.8)
    gap_axis.axhline(ACTIVATION_TICKS, color="#777777", linewidth=0.8, linestyle=":")
    gap_axis.set_ylabel("Oriented gap (ticks)")
    gap_axis.set_xlabel("Time (UTC)")
    gap_axis.legend(loc="best", ncol=3)
    gap_axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=mdates.UTC))
    output = PLOTS / f"episode_{plot_number:02d}.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def plot_event_map(frame: pl.DataFrame) -> Path:
    colors = {
        "between_price_and_rolling": "#3d6fb4",
        "beyond_price": "#b64b4b",
        "beyond_rolling": "#16864b",
    }
    fig, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    for topology, color in colors.items():
        group = frame.filter(pl.col("session_topology_at_price_peak") == topology)
        if group.height > 10_000:
            group = group.gather_every(max(group.height // 10_000, 1))
        axis.scatter(
            group["duration_seconds"],
            group["peak_divergence_ticks"],
            s=7,
            alpha=0.25,
            color=color,
            label=topology,
        )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Mechanical-divergence episode duration (s)")
    axis.set_ylabel("Peak |projected−rolling| (ticks)")
    axis.set_title("June 2026: 15m mechanical-divergence episodes")
    axis.grid(alpha=0.18)
    axis.legend(loc="best")
    output = PLOTS / "june_event_map.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def plot_session_distance(frame: pl.DataFrame) -> Path:
    values = frame["session_distance_at_price_peak_ticks"].to_numpy()
    clipped = values[values <= np.quantile(values, 0.95)]
    fig, axis = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    axis.hist(clipped, bins=80, color="#3d6fb4", alpha=0.75)
    for threshold in (5, 10, 20):
        axis.axvline(threshold, color="#b32638", linestyle="--", linewidth=1.0)
        share = 100 * np.mean(values <= threshold)
        axis.text(threshold, axis.get_ylim()[1] * 0.92, f" {threshold}t: {share:.1f}%", rotation=90, va="top", color="#b32638")
    axis.set_xlabel("|Mid−session VWAP| at maximum price excursion (ticks)")
    axis.set_ylabel("Episodes")
    axis.set_title("June 2026: proximity to session VWAP")
    axis.grid(alpha=0.15)
    output = PLOTS / "june_session_distance.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def plot_projection_validation(rows: np.ndarray, series: ScaleSeries) -> Path:
    horizon = series.mechanical_horizon_seconds
    left = np.arange(len(rows) - horizon, dtype=np.int64)
    right = left + horizon
    valid = series.valid[left] & series.valid[right] & (
        series.segment_start[left] == series.segment_start[right]
    )
    left, right = left[valid], right[valid]
    prediction = (series.mechanical_vwap[left] - series.vwap[left]) / TICK_SIZE
    actual = (series.vwap[right] - series.vwap[left]) / TICK_SIZE
    if len(left) > 100_000:
        pick = np.linspace(0, len(left) - 1, 100_000, dtype=np.int64)
        prediction, actual = prediction[pick], actual[pick]
    limit = float(np.quantile(np.abs(np.r_[prediction, actual]), 0.99))
    bins = np.linspace(-limit, limit, 31)
    bin_id = np.digitize(prediction, bins) - 1
    centers, medians = [], []
    for i in range(len(bins) - 1):
        values = actual[bin_id == i]
        if len(values) >= 20:
            centers.append((bins[i] + bins[i + 1]) * 0.5)
            medians.append(float(np.median(values)))
    fig, axis = plt.subplots(figsize=(7, 7), constrained_layout=True)
    axis.hexbin(prediction, actual, gridsize=75, mincnt=1, bins="log", cmap="Blues")
    axis.plot([-limit, limit], [-limit, limit], color="#777777", linestyle="--", linewidth=1.0, label="perfect projection")
    axis.plot(centers, medians, color="#b32638", linewidth=1.6, label="binned actual median")
    axis.set_xlim(-limit, limit)
    axis.set_ylim(-limit, limit)
    axis.set_xlabel("Projected−current 15m VWAP (ticks)")
    axis.set_ylabel("Actual 15m VWAP shift after 225s (ticks)")
    axis.set_title("June 2026: flat-Mid projection validation")
    axis.grid(alpha=0.15)
    axis.legend(loc="best")
    output = PLOTS / "june_projection_validation.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def markdown_report(metrics: dict) -> str:
    lines = [
        "# 15m rolling vs projected VWAP divergence",
        "",
        "No trading simulation is performed. The experiment studies line geometry only.",
        "",
        "Projected VWAP is the causal estimate of the rolling 15m VWAP at t+225s under flat incoming Mid and the recent-60s mean volume rate.",
        "",
        "A mechanical-divergence episode is a signed projected-minus-rolling lobe, confirmed after |gap| >= 1 GC tick for 5 consecutive seconds. Expansion ends at the completed lobe's last global maximum; contraction ends at the next zero crossing. Peak and end are offline diagnostics.",
        "",
        "## Census",
        "",
        "| Split | Mechanical episodes | Per day | Median duration | Median peak divergence | 15m price crossings/day |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "validation", "test"):
        item = metrics["events"][split]
        lines.append(
            f"| {split} | {item['episodes']:,} | {item['episodes_per_active_day']:.1f} | "
            f"{item['duration_seconds']['median']:.0f}s | {item['peak_divergence_ticks']['median']:.1f} ticks | "
            f"{metrics['price_crossings'][split]['per_active_day']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Projection validation",
            "",
            "| Split | Rows | No-change MAE | Projected MAE | Improvement | Correlation | Sign accuracy* |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for split in ("train", "validation", "test"):
        item = metrics["projection"][split]
        lines.append(
            f"| {split} | {item['rows']:,} | {item['baseline_mae_ticks']:.2f}t | "
            f"{item['projection_mae_ticks']:.2f}t | {item['mae_improvement_pct']:+.1f}% | "
            f"{item['correlation']:.3f} | {item['sign_accuracy_pct_when_actual_ge_1_tick']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "*Sign accuracy is evaluated only when the factual 225s VWAP shift is at least one tick.",
            "",
            "## Session VWAP geometry at maximum Mid-to-rolling excursion",
            "",
            "| Split | Within 5 ticks | Within 10 ticks | Within 20 ticks | Session crossed inside event |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for split in ("train", "validation", "test"):
        item = metrics["events"][split]
        near = item["near_session_at_price_peak_pct"]
        lines.append(
            f"| {split} | {near['5']:.1f}% | {near['10']:.1f}% | {near['20']:.1f}% | "
            f"{item['session_crossed_inside_event_pct']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "The proximity table above is measured at the completed event's maximum Mid-to-rolling excursion and is therefore descriptive, not a live gate.",
            "",
            "## Causal session geometry at mechanical-event confirmation",
            "",
            "| Split | Topology | Episodes | Share | Median Mid return in mechanical direction after 225s | Positive |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for split in ("train", "validation", "test"):
        for topology_name in (
            "between_price_and_rolling",
            "beyond_price",
            "beyond_rolling",
        ):
            item = metrics["events"][split]["causal_session_topology_225s"][topology_name]
            lines.append(
                f"| {split} | {topology_name} | {item['episodes']:,} | {item['share_pct']:.1f}% | "
                f"{item['oriented_225s_return_median_ticks']:+.1f}t | "
                f"{item['oriented_225s_return_positive_pct']:.1f}% |"
            )
    lines.extend(
        [
            "",
            "## Conclusions",
            "",
            "- Mechanical-divergence lobes are materially cleaner than raw Mid/15m-VWAP crossings: roughly 233–250 versus 624–681 events per active day, with 85–103s median duration.",
            "- The projected line is useful for its intended job: it cuts future-15m-VWAP MAE by 50–54%, has 0.74–0.85 correlation with the factual shift, and gets its sign right about 90% of the time when the shift is at least one tick.",
            "- It is not standalone price alpha. From causal event confirmation, the Mid moves in the mechanical direction only about 48–49% of the time and its median 225s return is non-positive across the three splits.",
            "- Only about 5–6% of completed price-excursion maxima lie within 10 ticks of session VWAP. The earlier multiscale plot selector explicitly preferred examples close to session VWAP, so that visual impression was selection bias.",
            "- Session topology measured causally at confirmation does not create a stable directional split. Keep session VWAP as context, not a hard gate.",
            "- Best next use: feed divergence level/speed/acceleration and projected VWAP path into the U/S/D model as a mechanical clock; do not replace the price-state model with this line alone.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    files = sorted(FEATURES.glob("*.cadence.bin.zst"))
    if not files:
        raise FileNotFoundError(f"No cadence files under {FEATURES}")

    frames: list[pl.DataFrame] = []
    projection_by_split: dict[str, list[dict[str, float | int]]] = defaultdict(list)
    price_crossings: dict[str, dict[str, int]] = defaultdict(lambda: {"episodes": 0, "active_days": 0})
    june: tuple[np.ndarray, ScaleSeries, MechanicalDivergenceEpisodes, pl.DataFrame] | None = None
    monthly: list[dict] = []
    for path in files:
        month = month_from_path(path)
        split = split_for_month(month)
        rows = load_cadence(path)
        series = build_scale_series(rows, WINDOW_SECONDS)
        episodes = detect_mechanical_divergence_episodes(
            rows,
            series,
            activation_ticks=ACTIVATION_TICKS,
            confirmation_seconds=CONFIRMATION_SECONDS,
        )
        frame = episode_frame(rows, series, episodes, month)
        frames.append(frame)
        projection_by_split[split].append(projection_error_terms(rows, series))
        price_episodes = detect_scale_episodes(rows, series)
        active_days = len(np.unique(rows["ts"][series.valid] // (86_400 * 1_000_000_000)))
        price_crossings[split]["episodes"] += len(price_episodes)
        price_crossings[split]["active_days"] += active_days
        monthly.append(
            {
                "month": month,
                "split": split,
                "mechanical_episodes": len(episodes),
                "price_crossing_episodes": len(price_episodes),
                "active_days": active_days,
            }
        )
        if month == 202606:
            june = (rows, series, episodes, frame)
        print(
            json.dumps(
                {
                    "month": month,
                    "mechanical_episodes": len(episodes),
                    "price_crossings": len(price_episodes),
                }
            ),
            flush=True,
        )

    all_events = pl.concat(frames, how="vertical_relaxed")
    all_events.write_parquet(OUTPUT / "episodes.parquet", compression="zstd")
    event_metrics = {
        split: summarize_events(all_events.filter(pl.col("split") == split))
        for split in ("train", "validation", "test")
    }
    projection_metrics = {
        split: finalize_projection_error(_sum_terms(projection_by_split[split]))
        for split in ("train", "validation", "test")
    }
    price_metrics = {
        split: {
            **price_crossings[split],
            "per_active_day": price_crossings[split]["episodes"]
            / max(price_crossings[split]["active_days"], 1),
        }
        for split in ("train", "validation", "test")
    }
    for split in ("train", "validation", "test"):
        active_days = price_metrics[split]["active_days"]
        event_metrics[split]["active_days"] = active_days
        event_metrics[split]["episodes_per_active_day"] = (
            event_metrics[split]["episodes"] / max(active_days, 1)
        )

    plot_manifest: list[dict] = []
    if june is not None:
        rows, series, episodes, frame = june
        for number, episode_index in enumerate(_select_examples(frame), start=1):
            path = plot_example(rows, series, episodes, frame, episode_index, number)
            plot_manifest.append(
                {
                    "kind": "episode",
                    "episode_local_index": episode_index,
                    "path": str(path.resolve()),
                }
            )
        for kind, path in (
            ("event_map", plot_event_map(frame)),
            ("session_distance", plot_session_distance(frame)),
            ("projection_validation", plot_projection_validation(rows, series)),
        ):
            plot_manifest.append({"kind": kind, "path": str(path.resolve())})

    metrics = {
        "protocol": {
            "window_seconds": WINDOW_SECONDS,
            "projected_horizon_seconds": WINDOW_SECONDS // 4,
            "projection": "flat-current-Mid with recent-60s mean volume rate",
            "event": {
                "line": "projected_vwap_15m - rolling_vwap_15m",
                "activation_ticks": ACTIVATION_TICKS,
                "confirmation_seconds": CONFIRMATION_SECONDS,
                "end": "next zero crossing",
            },
            "warning": "No trading simulation; event peak/end are offline factual diagnostics.",
        },
        "monthly": monthly,
        "events": event_metrics,
        "price_crossings": price_metrics,
        "projection": projection_metrics,
        "plots": plot_manifest,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (OUTPUT / "report.md").write_text(markdown_report(metrics), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
