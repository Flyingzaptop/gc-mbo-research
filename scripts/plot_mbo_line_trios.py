from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from analyze_mbo_lines import (
    HORIZON,
    MONTHS,
    REPORT as SOURCE_REPORT,
    continuous_candidates,
    month_path,
    outcome,
)
from gc_mbo.binary import load_cadence
from gc_mbo.dataset import NS_SECOND
from gc_mbo.mbo_lines import TICK_SIZE, MboLines, build_mbo_lines


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/plots/mbo-line-trios"
REPORT = ROOT / "artifacts/reports/mbo_line_trios.json"


FUNCTIONS = (
    ("mechanical-vwap-120", "Mechanical VWAP +120s", "mechanical_vwap_120"),
    ("microprice", "Microprice", "microprice"),
    ("mlofi-depth-fair", "MLOFI/depth fair value", "flow_fair_value"),
    ("persistent-depth-micro", "Persistent-depth microprice proxy", "persistent_microprice"),
    ("sweep-asymmetry-centre", "Depth-10 sweep-asymmetry centre", "liquidity_center"),
    ("residual-flow-fair", "Residual-flow fair value", "residual_flow_fair_value"),
    ("absorption-replenishment", "Absorption/replenishment fair-value proxy", "absorption_fair_value"),
)


def function_values(lines: MboLines, attribute: str) -> np.ndarray:
    if attribute == "absorption_fair_value":
        return lines.mid + 2 * TICK_SIZE * lines.absorption_replenishment_score
    return getattr(lines, attribute)


def utc_time(ts_ns: int) -> datetime:
    return datetime.fromtimestamp(ts_ns / 1e9, tz=UTC)


def independent_candidates(rows: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    kept: list[int] = []
    last_by_symbol: dict[int, int] = {}
    for index in candidates:
        index = int(index)
        symbol = int(rows["symbol"][index])
        previous = last_by_symbol.get(symbol, -10**9)
        if index - previous >= HORIZON:
            kept.append(index)
            last_by_symbol[symbol] = index
    return np.asarray(kept, dtype=np.int64)


def association(
    rows: np.ndarray,
    lines: MboLines,
    candidates: np.ndarray,
    values: np.ndarray,
) -> dict[str, object]:
    direction = np.sign(lines.vwap_5m[candidates] - lines.mid[candidates])
    displacement = direction * (values[candidates] - lines.mid[candidates]) / TICK_SIZE
    result: dict[str, object] = {
        "samples": len(candidates),
        "aligned_with_vwap_pct": float(np.mean(displacement > 0) * 100),
        "median_directional_displacement_ticks": float(np.median(displacement)),
        "horizons": {},
    }
    for horizon in (30, 60, 120):
        future = candidates + horizon
        price_progress = direction * (lines.mid[future] - lines.mid[candidates]) / TICK_SIZE
        gap_now = np.abs(lines.vwap_5m[candidates] - lines.mid[candidates]) / TICK_SIZE
        gap_future = np.abs(lines.vwap_5m[future] - lines.mid[future]) / TICK_SIZE
        gap_shrink = gap_now - gap_future
        aligned = displacement > 0
        opposed = displacement < 0
        correlation = (
            float(np.corrcoef(displacement, price_progress)[0, 1])
            if np.std(displacement) > 0 and np.std(price_progress) > 0
            else 0.0
        )
        result["horizons"][str(horizon)] = {
            "correlation_with_price_progress": correlation,
            "aligned": {
                "samples": int(aligned.sum()),
                "mean_price_progress_ticks": float(price_progress[aligned].mean()) if aligned.any() else 0.0,
                "price_progress_positive_pct": float(np.mean(price_progress[aligned] > 0) * 100) if aligned.any() else 0.0,
                "mean_gap_shrink_ticks": float(gap_shrink[aligned].mean()) if aligned.any() else 0.0,
            },
            "opposed": {
                "samples": int(opposed.sum()),
                "mean_price_progress_ticks": float(price_progress[opposed].mean()) if opposed.any() else 0.0,
                "price_progress_positive_pct": float(np.mean(price_progress[opposed] > 0) * 100) if opposed.any() else 0.0,
                "mean_gap_shrink_ticks": float(gap_shrink[opposed].mean()) if opposed.any() else 0.0,
            },
        }
    return result


def draw_trio(
    rows: np.ndarray,
    lines: MboLines,
    entry: int,
    values: np.ndarray,
    label: str,
    title_prefix: str,
    path: Path,
) -> None:
    left, right = entry - 120, entry + 240
    sl = slice(left, right + 1)
    time = [utc_time(int(value)) for value in rows["ts"][sl]]
    event_time = utc_time(int(rows["ts"][entry]))
    event_outcome, _ = outcome(lines, entry)
    displacement = (values[entry] - lines.mid[entry]) / TICK_SIZE
    figure, axis = plt.subplots(figsize=(14, 5.2), dpi=155)
    axis.plot(time, lines.mid[sl], color="#202124", linewidth=1.35, label="Mid price", zorder=4)
    axis.plot(time, lines.vwap_5m[sl], color="#6a1b9a", linewidth=1.8, label="VWAP 5m", zorder=3)
    axis.plot(time, values[sl], color="#ef6c00", linewidth=1.15, linestyle="--", label=label, zorder=5)
    axis.axvline(event_time, color="#d81b60", linewidth=1, linestyle=":", label="Gap event")
    axis.set_title(
        f"{title_prefix} | {event_time:%Y-%m-%d %H:%M:%S} UTC | {event_outcome}\n"
        f"function - mid at event: {displacement:+.2f} ticks"
    )
    axis.set_xlabel("Exchange event time (UTC)")
    axis.set_ylabel("GC price (USD/oz)")
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=UTC))
    axis.grid(alpha=0.22)
    axis.legend(loc="best", ncol=4, fontsize=8)
    axis.margins(x=0.005, y=0.06)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def contact_sheet(paths: list[Path], slug: str, label: str) -> Path:
    figure, axes = plt.subplots(5, 2, figsize=(20, 22), dpi=95)
    for axis, path in zip(axes.ravel(), paths):
        axis.imshow(plt.imread(path))
        axis.axis("off")
    figure.suptitle(f"Mid price + VWAP 5m + {label}: same 10 events", fontsize=15)
    figure.tight_layout(rect=(0, 0, 1, 0.985), pad=0.45)
    output = OUTPUT / f"contact-{slug}.png"
    figure.savefig(output, dpi=95)
    plt.close(figure)
    return output


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for old in OUTPUT.glob("*.png"):
        old.unlink()
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    chosen_by_month: dict[int, list[dict[str, object]]] = {month: [] for month in MONTHS}
    for item in source["visual_events"]:
        chosen_by_month[int(item["month"])].append(item)

    report: dict[str, object] = {
        "design": {
            "visual_events": "same fixed 5 June + 5 July events as mbo_line_study",
            "chart": "exactly mid price, rolling VWAP 5m, and one causal function",
            "association_sample": "2-tick gap events spaced by at least 120 seconds",
            "trading_simulation": "none",
            "proxy_warning": "persistent depth, sweep asymmetry, and absorption lines are cadence-level price-equivalent proxies",
        },
        "functions": {},
    }
    month_data: dict[int, tuple[np.ndarray, MboLines, np.ndarray, list[int]]] = {}
    for month in MONTHS:
        rows = load_cadence(month_path(month))
        lines = build_mbo_lines(rows)
        independent = independent_candidates(rows, continuous_candidates(rows, lines))
        timestamps = rows["ts"].astype(np.int64)
        chosen = []
        for item in chosen_by_month[month]:
            target = int(datetime.fromisoformat(str(item["timestamp"])).timestamp() * 1e9)
            pos = int(np.searchsorted(timestamps, target))
            if pos >= len(rows) or int(timestamps[pos]) != target:
                raise RuntimeError(f"visual event missing: {item['timestamp']}")
            chosen.append(pos)
        month_data[month] = (rows, lines, independent, chosen)

    for slug, label, attribute in FUNCTIONS:
        function_dir = OUTPUT / slug
        function_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        function_report: dict[str, object] = {"label": label, "months": {}}
        event_number = 0
        for month in MONTHS:
            rows, lines, independent, chosen = month_data[month]
            values = function_values(lines, attribute)
            function_report["months"][str(month)] = association(
                rows, lines, independent, values
            )
            for entry in chosen:
                event_number += 1
                path = function_dir / f"{event_number:02d}-{month}-{utc_time(int(rows['ts'][entry])):%Y%m%d-%H%M%S}.png"
                draw_trio(
                    rows,
                    lines,
                    entry,
                    values,
                    label,
                    f"Event {event_number}/10",
                    path,
                )
                paths.append(path)
        sheet = contact_sheet(paths, slug, label)
        function_report["contact_sheet"] = sheet.relative_to(ROOT).as_posix()
        function_report["images"] = [path.relative_to(ROOT).as_posix() for path in paths]
        report["functions"][slug] = function_report
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"functions": len(FUNCTIONS), "images": len(FUNCTIONS) * 10, "report": str(REPORT)}))


if __name__ == "__main__":
    main()
