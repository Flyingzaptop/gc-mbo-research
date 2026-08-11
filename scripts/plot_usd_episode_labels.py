from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from gc_mbo.binary import load_cadence, unpack_symbol
from gc_mbo.mbo_lines import TICK_SIZE
from gc_mbo.state_transition import build_state_series
from gc_mbo.usd_poc import load_month_cache


ROOT = Path(__file__).resolve().parents[1]
MONTH = 202606
CACHE = ROOT / "artifacts" / "cache" / "usd_poc_v1" / str(MONTH)
CADENCE = (
    ROOT
    / "artifacts"
    / "features"
    / "glbx-mdp3-20260601-20260630.mbo.dbn.zst.cadence.bin.zst"
)
OUTPUT = ROOT / "artifacts" / "plots" / "usd_poc_v1" / "label_audit"


def select_examples(cache) -> list[tuple[str, int]]:
    episode = cache.episodes
    duration = episode.end - episode.raw_start
    u_seconds = episode.peak - episode.raw_start
    s_seconds = np.where(
        episode.d_start >= 0,
        episode.d_start - episode.peak,
        episode.end - episode.peak,
    )
    d_seconds = np.where(episode.d_start >= 0, episode.end - episode.d_start, 0)
    used: set[int] = set()
    selected: list[tuple[str, int]] = []

    def pick(label: str, target: int, mask: np.ndarray) -> None:
        candidates = np.flatnonzero(mask & ~np.isin(np.arange(len(episode)), list(used)))
        if not len(candidates):
            raise RuntimeError(f"no candidate for {label}")
        chosen = int(candidates[np.argmin(np.abs(duration[candidates] - target))])
        used.add(chosen)
        selected.append((label, chosen))

    normal = (s_seconds > 0) & (d_seconds > 0) & (episode.peak >= episode.confirm)
    pick("typical-above", 18, normal & (episode.orientation > 0))
    pick("typical-below", 18, normal & (episode.orientation < 0))
    pick("short", 7, normal)
    pick("medium", 67, normal)
    pick("long", 198, normal)
    pick("very-long", 292, normal & (duration <= 480))
    pick("no-D-above", 30, (d_seconds == 0) & (episode.orientation > 0))
    pick("no-D-below", 30, (d_seconds == 0) & (episode.orientation < 0))
    pick("zero-S", 60, (s_seconds == 0) & (duration >= 10))
    pick("peak-before-confirm", 30, episode.peak < episode.confirm)
    return selected


def plot_one(rows, series, cache, label: str, episode_index: int, number: int) -> dict:
    episode = cache.episodes
    raw_start = int(episode.raw_start[episode_index])
    confirm = int(episode.confirm[episode_index])
    end = int(episode.end[episode_index])
    peak = int(episode.peak[episode_index])
    d_start = int(episode.d_start[episode_index])
    orientation = int(episode.orientation[episode_index])
    phase_end_s = d_start if d_start >= 0 else end
    u_seconds = peak - raw_start
    s_seconds = phase_end_s - peak
    d_seconds = end - d_start if d_start >= 0 else 0
    left = max(raw_start - 20, 0)
    right = min(end + 11, len(rows))
    times = rows["ts"][left:right].astype("datetime64[ns]")
    mid = series.mid[left:right]
    vwap = series.lines.vwap_5m[left:right]
    oriented_gap = orientation * (series.mid[left:right] - series.lines.vwap_5m[left:right]) / TICK_SIZE

    raw_time = np.datetime64(int(rows["ts"][raw_start]), "ns")
    confirm_time = np.datetime64(int(rows["ts"][confirm]), "ns")
    peak_time = np.datetime64(int(rows["ts"][peak]), "ns")
    end_time = np.datetime64(int(rows["ts"][end]), "ns")
    d_time = np.datetime64(int(rows["ts"][d_start]), "ns") if d_start >= 0 else None
    phase_spans = [
        (raw_time, peak_time, "#4b8bd8", "U"),
        (peak_time, d_time or end_time, "#e7a335", "S"),
    ]
    if d_time is not None:
        phase_spans.append((d_time, end_time, "#d85b66", "D"))

    fig, (price_axis, gap_axis) = plt.subplots(
        2,
        1,
        figsize=(15, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1.0]},
        constrained_layout=True,
    )
    for axis in (price_axis, gap_axis):
        for start, stop, color, _ in phase_spans:
            if stop > start:
                axis.axvspan(start, stop, color=color, alpha=0.15, linewidth=0)
        axis.axvspan(raw_time, confirm_time, color="#777777", alpha=0.10, hatch="///", linewidth=0)
        axis.axvline(raw_time, color="#555555", linestyle=":", linewidth=1.0)
        axis.axvline(confirm_time, color="#222222", linestyle="--", linewidth=1.0)
        axis.axvline(peak_time, color="#14834b", linestyle="--", linewidth=1.3)
        if d_time is not None:
            axis.axvline(d_time, color="#c87512", linestyle="--", linewidth=1.2)
        axis.axvline(end_time, color="#a31e2d", linestyle="-.", linewidth=1.2)
        axis.grid(alpha=0.20)

    price_axis.plot(times, mid, label="Mid", color="#202020", linewidth=1.15)
    price_axis.plot(times, vwap, label="VWAP 5m", color="#743db0", linewidth=1.35)
    price_axis.scatter([peak_time], [series.mid[peak]], color="#14834b", marker="o", s=45, zorder=5, label="last global peak gap")
    marker_labels = [
        (raw_time, "raw cross", 0.98, "#555555"),
        (confirm_time, "confirmed", 0.84, "#222222"),
        (peak_time, "U→S", 0.98, "#14834b"),
        (end_time, "exit cross", 0.98, "#a31e2d"),
    ]
    if d_time is not None:
        marker_labels.append((d_time, "S→D", 0.84, "#c87512"))
    for x_value, text, height, color in marker_labels:
        price_axis.annotate(
            text,
            xy=(x_value, height),
            xycoords=("data", "axes fraction"),
            xytext=(2, -2),
            textcoords="offset points",
            rotation=90,
            va="top",
            ha="left",
            fontsize=8,
            color=color,
        )
    price_axis.set_ylabel("GC price (USD/oz)")
    price_axis.legend(loc="best", ncol=3)
    relation = "Mid > VWAP" if orientation > 0 else "Mid < VWAP"
    zero_note = " | S=0" if s_seconds == 0 else ""
    zero_note += " | D=0" if d_seconds == 0 else ""
    price_axis.set_title(
        f"#{number:02d} {label} | {unpack_symbol(int(episode.symbol[episode_index]))} | "
        f"{relation} | total {end - raw_start}s | U/S/D={u_seconds}/{s_seconds}/{d_seconds}s{zero_note}"
    )

    gap_axis.plot(times, oriented_gap, color="#303030", linewidth=1.0, label="oriented |Price−VWAP| gap")
    gap_axis.axhline(0.0, color="#777777", linewidth=0.8)
    gap_axis.axhline(1.0, color="#777777", linewidth=0.8, linestyle=":", label="1-tick confirmation level")
    gap_axis.set_ylabel("Oriented gap (ticks)")
    gap_axis.set_xlabel("Time (UTC)")
    handles, labels = gap_axis.get_legend_handles_labels()
    handles.extend(
        [
            Patch(facecolor="#4b8bd8", alpha=0.15, label="U expansion"),
            Patch(facecolor="#e7a335", alpha=0.15, label="S stagnation"),
            Patch(facecolor="#d85b66", alpha=0.15, label="D contraction"),
        ]
    )
    labels.extend(["U expansion", "S stagnation", "D contraction"])
    gap_axis.legend(handles, labels, loc="best", ncol=5)
    gap_axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=mdates.UTC))

    output = OUTPUT / f"episode_{number:02d}_{label}.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return {
        "number": number,
        "label": label,
        "path": str(output.resolve()),
        "source": str(CADENCE.resolve()),
        "month": MONTH,
        "episode_index": episode_index,
        "episode_id": int(episode.episode_id[episode_index]),
        "symbol": unpack_symbol(int(episode.symbol[episode_index])),
        "raw_start_row": raw_start,
        "confirm_row": confirm,
        "peak_row": peak,
        "d_start_row": d_start,
        "end_row": end,
        "orientation": orientation,
        "duration_seconds": end - raw_start,
        "u_seconds": u_seconds,
        "s_seconds": s_seconds,
        "d_seconds": d_seconds,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = load_month_cache(CACHE)
    rows = load_cadence(CADENCE)
    series = build_state_series(rows)
    selected = select_examples(cache)
    manifest = [
        plot_one(rows, series, cache, label, episode_index, number)
        for number, (label, episode_index) in enumerate(selected, 1)
    ]
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"images": len(manifest), "output": str(OUTPUT.resolve())}, indent=2))


if __name__ == "__main__":
    main()
