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
from gc_mbo.multiscale_vwap import (
    ScaleEpisodes,
    ScaleSeries,
    build_scale_series,
    detect_scale_episodes,
    hindsight_peak_pnl,
)
from gc_mbo.usd_poc import month_from_path


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts" / "features"
OUTPUT = ROOT / "artifacts" / "reports" / "multiscale_vwap"
PLOTS = ROOT / "artifacts" / "plots" / "multiscale_vwap"
WINDOWS = (900, 1800, 3600)
TARGET_MIN_SECONDS = 60
TARGET_MAX_SECONDS = 600
TARGET_MIN_AMPLITUDE_TICKS = 10.0


def split_for_month(month: int) -> str:
    if month <= 202605:
        return "train"
    if month == 202606:
        return "validation"
    if month == 202607:
        return "test"
    raise ValueError(month)


def episode_frame(
    rows: np.ndarray,
    series: ScaleSeries,
    episodes: ScaleEpisodes,
    month: int,
) -> pl.DataFrame:
    duration = episodes.duration_seconds
    oracle = hindsight_peak_pnl(series, episodes)
    target = (
        (duration >= TARGET_MIN_SECONDS)
        & (duration <= TARGET_MAX_SECONDS)
        & (episodes.amplitude_ticks >= TARGET_MIN_AMPLITUDE_TICKS)
    )
    ts = rows["ts"][episodes.raw_start].astype(np.int64)
    return pl.DataFrame(
        {
            "window_minutes": np.full(len(episodes), series.window_seconds // 60, dtype=np.int16),
            "mechanical_horizon_seconds": np.full(
                len(episodes), series.mechanical_horizon_seconds, dtype=np.int16
            ),
            "month": np.full(len(episodes), month, dtype=np.int32),
            "split": np.full(len(episodes), split_for_month(month)),
            "episode_local_index": np.arange(len(episodes), dtype=np.int32),
            "symbol": [unpack_symbol(int(value)) for value in episodes.symbol],
            "raw_start": episodes.raw_start,
            "confirm": episodes.confirm,
            "peak": episodes.peak,
            "end": episodes.end,
            "orientation": episodes.orientation,
            "duration_seconds": duration,
            "live_seconds": episodes.live_seconds,
            "amplitude_ticks": episodes.amplitude_ticks,
            "target_research_universe": target,
            "hindsight_peak_pnl_usd": oracle,
            "start_ts": ts,
            "utc_day": ts // (86_400 * 1_000_000_000),
        }
    )


def summarize(frame: pl.DataFrame) -> dict:
    pnl = frame["hindsight_peak_pnl_usd"].to_numpy()
    duration = frame["duration_seconds"].to_numpy()
    amplitude = frame["amplitude_ticks"].to_numpy()
    active_days = frame["utc_day"].n_unique() if frame.height else 0
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    return {
        "episodes": frame.height,
        "active_days": active_days,
        "episodes_per_active_day": frame.height / max(active_days, 1),
        "live_1s_samples": int(frame["live_seconds"].sum()) if frame.height else 0,
        "two_prefix_samples_per_epoch": frame.height * 2,
        "duration_seconds": {
            "median": float(np.median(duration)) if len(duration) else None,
            "p75": float(np.quantile(duration, 0.75)) if len(duration) else None,
            "p90": float(np.quantile(duration, 0.90)) if len(duration) else None,
        },
        "amplitude_ticks": {
            "median": float(np.median(amplitude)) if len(amplitude) else None,
            "p75": float(np.quantile(amplitude, 0.75)) if len(amplitude) else None,
            "p90": float(np.quantile(amplitude, 0.90)) if len(amplitude) else None,
        },
        "hindsight_oracle": {
            "trades": len(pnl),
            "win_rate_pct": float(100 * np.mean(pnl > 0)) if len(pnl) else None,
            "net_pnl_usd": float(np.sum(pnl)),
            "mean_pnl_usd": float(np.mean(pnl)) if len(pnl) else None,
            "pnl_per_active_day_usd": float(np.sum(pnl) / max(active_days, 1)),
            "profit_factor": float(np.sum(wins) / max(-np.sum(losses), 1e-12)),
        },
    }


def select_plot_episode(
    rows: np.ndarray,
    series: ScaleSeries,
    episodes: ScaleEpisodes,
) -> int:
    target_duration = {900: 180, 1800: 240, 3600: 300}[series.window_seconds]
    duration = episodes.duration_seconds
    session_distance = np.abs(
        series.mid[episodes.peak] - series.session_vwap[episodes.peak]
    ) / TICK_SIZE
    eligible = (
        (duration >= TARGET_MIN_SECONDS)
        & (duration <= TARGET_MAX_SECONDS)
        & (episodes.amplitude_ticks >= TARGET_MIN_AMPLITUDE_TICKS)
        & (session_distance <= 100)
    )
    candidates = np.flatnonzero(eligible)
    if not len(candidates):
        candidates = np.flatnonzero(
            (duration >= TARGET_MIN_SECONDS) & (duration <= TARGET_MAX_SECONDS)
        )
    score = (
        np.abs(duration[candidates] - target_duration) / target_duration
        + 0.01 * session_distance[candidates]
    )
    return int(candidates[np.argmin(score)])


def plot_example(
    rows: np.ndarray,
    series: ScaleSeries,
    episodes: ScaleEpisodes,
    episode: int,
) -> Path:
    start = int(episodes.raw_start[episode])
    confirm = int(episodes.confirm[episode])
    peak = int(episodes.peak[episode])
    end = int(episodes.end[episode])
    left = max(start - 60, 0)
    right = min(end + 61, len(rows))
    times = rows["ts"][left:right].astype("datetime64[ns]")
    start_time = np.datetime64(int(rows["ts"][start]), "ns")
    confirm_time = np.datetime64(int(rows["ts"][confirm]), "ns")
    peak_time = np.datetime64(int(rows["ts"][peak]), "ns")
    end_time = np.datetime64(int(rows["ts"][end]), "ns")
    orientation = int(episodes.orientation[episode])
    window_minutes = series.window_seconds // 60
    horizon = series.mechanical_horizon_seconds

    fig, (price_axis, gap_axis) = plt.subplots(
        2,
        1,
        figsize=(15, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        constrained_layout=True,
    )
    for axis in (price_axis, gap_axis):
        axis.axvspan(start_time, end_time, color="#7f7f7f", alpha=0.07)
        axis.axvline(start_time, color="#555555", linestyle=":", linewidth=1.0)
        axis.axvline(confirm_time, color="#333333", linestyle="--", linewidth=1.0)
        axis.axvline(peak_time, color="#16864b", linestyle="--", linewidth=1.2)
        axis.axvline(end_time, color="#b32638", linestyle="-.", linewidth=1.2)
        axis.grid(alpha=0.20)

    price_axis.plot(times, series.mid[left:right], color="#222222", linewidth=1.0, label="Mid")
    price_axis.plot(
        times,
        series.vwap[left:right],
        color="#7541b5",
        linewidth=1.4,
        label=f"VWAP {window_minutes}m",
    )
    price_axis.plot(
        times,
        series.session_vwap[left:right],
        color="#d17b13",
        linewidth=1.2,
        label="Session VWAP",
    )
    price_axis.plot(
        times,
        series.mechanical_vwap[left:right],
        color="#16864b",
        linewidth=1.2,
        linestyle="--",
        label=f"Mechanical VWAP {window_minutes}m (+{horizon}s)",
    )
    price_axis.scatter(
        [peak_time], [series.mid[peak]], color="#16864b", s=42, zorder=5, label="last max gap"
    )
    price_axis.annotate(
        "",
        xy=(peak_time, series.mid[peak]),
        xytext=(peak_time, series.vwap[peak]),
        arrowprops={"arrowstyle": "<->", "color": "#b32638", "linewidth": 1.3},
    )
    price_axis.text(
        peak_time,
        (series.mid[peak] + series.vwap[peak]) * 0.5,
        f" A={episodes.amplitude_ticks[episode]:.1f} ticks",
        color="#b32638",
        ha="left",
        va="center",
    )
    price_axis.set_ylabel("GC price (USD/oz)")
    price_axis.legend(loc="best", ncol=3)
    relation = "Mid > VWAP" if orientation > 0 else "Mid < VWAP"
    price_axis.set_title(
        f"{window_minutes}m episode | {unpack_symbol(int(episodes.symbol[episode]))} | "
        f"{relation} | T={end-start}s | A={episodes.amplitude_ticks[episode]:.1f} ticks"
    )

    rolling_gap = orientation * (series.mid[left:right] - series.vwap[left:right]) / TICK_SIZE
    mechanical_gap = orientation * (
        series.mid[left:right] - series.mechanical_vwap[left:right]
    ) / TICK_SIZE
    session_gap = orientation * (
        series.mid[left:right] - series.session_vwap[left:right]
    ) / TICK_SIZE
    gap_axis.plot(times, rolling_gap, color="#7541b5", linewidth=1.0, label="Mid−rolling VWAP")
    gap_axis.plot(times, mechanical_gap, color="#16864b", linewidth=1.0, linestyle="--", label="Mid−mechanical")
    gap_axis.plot(times, session_gap, color="#d17b13", linewidth=1.0, label="Mid−session")
    gap_axis.axhline(0, color="#777777", linewidth=0.8)
    gap_axis.set_ylabel("Oriented gap (ticks)")
    gap_axis.set_xlabel("Time (UTC)")
    gap_axis.legend(loc="best", ncol=3)
    gap_axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=mdates.UTC))
    output = PLOTS / f"example_{window_minutes}m.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def plot_distribution(frame: pl.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for axis, window in zip(axes, (15, 30, 60)):
        data = frame.filter(
            (pl.col("window_minutes") == window) & (pl.col("split") == "validation")
        )
        duration = data["duration_seconds"].to_numpy()
        amplitude = data["amplitude_ticks"].to_numpy()
        if len(duration) > 10_000:
            pick = np.linspace(0, len(duration) - 1, 10_000, dtype=np.int64)
            duration, amplitude = duration[pick], amplitude[pick]
        axis.scatter(duration, amplitude, s=5, alpha=0.18, color="#3d6fb4")
        axis.axvspan(TARGET_MIN_SECONDS, TARGET_MAX_SECONDS, color="#16864b", alpha=0.07)
        axis.axhline(TARGET_MIN_AMPLITUDE_TICKS, color="#16864b", linestyle="--", linewidth=1.0)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(f"VWAP {window}m")
        axis.set_xlabel("Episode duration (s)")
        axis.set_ylabel("Amplitude (ticks)")
        axis.grid(alpha=0.18)
    output = PLOTS / "duration_amplitude_june.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def markdown_report(report: dict) -> str:
    lines = [
        "# Multi-scale VWAP episode census",
        "",
        "Mechanical VWAP is a causal flat-current-Mid, base-volume projection at 25% of the rolling window: +225/+450/+900 seconds.",
        "",
        "Research target universe only: duration 60–600s and completed amplitude ≥10 ticks. This filter is hindsight and cannot be used directly as a live gate.",
        "",
        "| Scale | Split | All episodes | Target episodes | Target/day | Target 1s samples | Oracle PnL | Oracle/day |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for window in (15, 30, 60):
        for split in ("train", "validation", "test"):
            item = report[str(window)][split]
            target = item["target"]
            lines.append(
                f"| {window}m | {split} | {item['all']['episodes']:,} | {target['episodes']:,} | "
                f"{target['episodes_per_active_day']:.1f} | {target['live_1s_samples']:,} | "
                f"${target['hindsight_oracle']['net_pnl_usd']:+,.2f} | "
                f"${target['hindsight_oracle']['pnl_per_active_day_usd']:+.2f} |"
            )
    lines.extend(
        [
            "",
            "Oracle entry is the completed-episode last maximum gap and therefore uses future information. It is only an upper-bound diagnostic with cadence BBO, variable spread, 1 oz and $0.25 commission per side; no 50ms latency or cTrader basis.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    frames: list[pl.DataFrame] = []
    files = sorted(FEATURES.glob("*.cadence.bin.zst"))
    for path in files:
        month = month_from_path(path)
        rows = load_cadence(path)
        for window in WINDOWS:
            series = build_scale_series(rows, window)
            episodes = detect_scale_episodes(rows, series)
            frames.append(episode_frame(rows, series, episodes, month))
            print(
                json.dumps(
                    {
                        "month": month,
                        "window_minutes": window // 60,
                        "episodes": len(episodes),
                    }
                ),
                flush=True,
            )
    frame = pl.concat(frames, how="vertical_relaxed")
    frame.write_parquet(OUTPUT / "episodes.parquet", compression="zstd")
    report: dict[str, dict] = {}
    for window in (15, 30, 60):
        report[str(window)] = {}
        for split in ("train", "validation", "test"):
            subset = frame.filter(
                (pl.col("window_minutes") == window) & (pl.col("split") == split)
            )
            target = subset.filter(pl.col("target_research_universe"))
            report[str(window)][split] = {
                "all": summarize(subset),
                "target": summarize(target),
            }

    june_path = next(path for path in files if month_from_path(path) == 202606)
    june_rows = load_cadence(june_path)
    plot_manifest = []
    for window in WINDOWS:
        series = build_scale_series(june_rows, window)
        episodes = detect_scale_episodes(june_rows, series)
        chosen = select_plot_episode(june_rows, series, episodes)
        output = plot_example(june_rows, series, episodes, chosen)
        plot_manifest.append(
            {
                "window_minutes": window // 60,
                "path": str(output.resolve()),
                "episode_local_index": chosen,
                "duration_seconds": int(episodes.duration_seconds[chosen]),
                "amplitude_ticks": float(episodes.amplitude_ticks[chosen]),
                "mechanical_horizon_seconds": series.mechanical_horizon_seconds,
            }
        )
    plot_manifest.append({"path": str(plot_distribution(frame).resolve())})
    output = {
        "protocol": {
            "windows_seconds": list(WINDOWS),
            "mechanical": "flat-current-Mid, recent-60s base volume, horizon=25% window",
            "confirmation": "1 tick for two consecutive 1s rows",
            "target_research_universe": {
                "duration_seconds": [TARGET_MIN_SECONDS, TARGET_MAX_SECONDS],
                "minimum_amplitude_ticks": TARGET_MIN_AMPLITUDE_TICKS,
                "warning": "completed-episode hindsight filter, not causal live gate",
            },
            "oracle_warning": "last global peak entry is future-informed and unattainable",
        },
        "results": report,
        "plots": plot_manifest,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    (OUTPUT / "report.md").write_text(markdown_report(report), encoding="utf-8")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
